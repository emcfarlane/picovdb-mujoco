//! The open .pvdb files, which all models of the process share, and the functions that plugin.c calls.
//!
//! MuJoCo doesn't say when its compiler is done with a file, nor when a model is gone that could get another mjData. So a
//! file that nobody uses stays open until a mjData is made without it, see init in plugin.c, and is read again if somebody
//! asks for it after that.
//!
//! What a file holds doesn't change while somebody uses it, so lookups need no lock. The list has a lock, and each file has
//! one to read and close it. Nobody waits for a file with the lock of the list, so to read one stops nobody who needs
//! another.

const std = @import("std");
const builtin = @import("builtin");
const Field = @import("field.zig").Field;
const Moments = @import("field.zig").Moments;
const Io = std.Io;

const gpa = if (builtin.is_test) std.testing.allocator else std.heap.c_allocator;
/// For what a file holds. It goes back to the system when the file is closed. Other allocators keep some of it, and the
/// process grew with each new file: by 15 MB with malloc of macOS, by 0.05 MB with Zig's smp_allocator.
const pages = if (builtin.is_test) std.testing.allocator else std.heap.page_allocator;
/// Any thread may use this one. "Single" means that it starts no others.
const io = Io.Threaded.global_single_threaded.io();

/// Files that nobody uses stay open up to so many bytes in all, or the last one alone, so that small models may take turns.
const SPARE = 64 << 20;
/// The same, after a file is read for a model that will be compiled. It may have several, so this is more than most models
/// need. It is there for programs that read many models and never compile them.
const WAITING = 1 << 30;

/// For the list and its order.
var lock: Io.Mutex = .init;
/// The last used first. A file that was closed stays in it, without its field, as the compiler may still ask for it.
var files: std.DoublyLinkedList = .{};

const File = struct {
    node: std.DoublyLinkedList.Node = .{},
    // A file that was replaced is another file.
    path: []const u8,
    stat: Io.File.Stat,
    /// To read and close the field.
    lock: Io.Mutex = .init,
    /// How many use the field, and 1 more while it is open.
    users: std.atomic.Value(u32) = .init(0),
    field: Field = .{},
    /// Volume, inertia and the box of the solid, also after the field is gone.
    inside: Moments = .{},

    fn of(node: *std.DoublyLinkedList.Node) *File {
        return @alignCast(@fieldParentPtr("node", node));
    }

    /// Only with its lock.
    fn read(self: *File) !void {
        const file = try Io.Dir.cwd().openFile(io, self.path, .{});
        defer file.close(io);
        if (!same(self.stat, try file.stat(io))) return error.FileChanged;
        const bytes = try pages.alloc(u8, @intCast(self.stat.size));
        defer pages.free(bytes);
        if (try file.readPositionalAll(io, bytes, 0) != bytes.len) return error.FileChanged;
        self.field = try .open(pages, bytes);
        if (self.inside.volume == 0) self.inside = self.field.inside; // only once, as others read it without the lock
        self.users.store(1, .release);
    }
};

/// A copy in place of a file can have its size and its time of change, as with cp -p and rsync -t, but not its inode and
/// the time when its status changed.
fn same(a: Io.File.Stat, b: Io.File.Stat) bool {
    return a.size == b.size and a.inode == b.inode and a.mtime.nanoseconds == b.mtime.nanoseconds and a.ctime.nanoseconds == b.ctime.nanoseconds;
}

/// Finds a file or opens it. It may be closed again before `use`. If it had to be read, the others that nobody uses may keep
/// `spare` bytes with it.
fn open(path: []const u8, spare: usize) !*File {
    var buffer: [Io.Dir.max_path_bytes]u8 = undefined;
    const full = buffer[0..try Io.Dir.cwd().realPathFile(io, path, &buffer)];
    const stat = try Io.Dir.cwd().statFile(io, full, .{});
    if (stat.kind != .file) return error.NotAFile;

    const file = try find(full, stat);
    {
        file.lock.lockUncancelable(io);
        defer file.lock.unlock(io);
        if (file.users.load(.monotonic) > 0) return file;
        try file.read(); // one that can't be read stays in the list, and is tried again next time
    }
    closeUnused(spare);
    return file;
}

/// The entry of a file, which is now the last used. A new one isn't read yet.
fn find(path: []const u8, stat: Io.File.Stat) !*File {
    lock.lockUncancelable(io);
    defer lock.unlock(io);
    var it = files.first;
    const file = while (it) |node| : (it = node.next) {
        const file: *File = .of(node);
        if (!same(file.stat, stat) or !std.mem.eql(u8, file.path, path)) continue;
        files.remove(node);
        break file;
    } else new: {
        const file = try gpa.create(File);
        errdefer gpa.destroy(file);
        file.* = .{ .path = try gpa.dupe(u8, path), .stat = stat };
        break :new file;
    };
    files.prepend(&file.node);
    return file;
}

/// The field stays until `leave`.
fn use(file: *File) !void {
    var users = file.users.load(.monotonic);
    while (users != 0) users = file.users.cmpxchgWeak(users, users + 1, .acquire, .monotonic) orelse return;
    file.lock.lockUncancelable(io);
    defer file.lock.unlock(io);
    if (file.users.load(.monotonic) == 0) try file.read();
    _ = file.users.fetchAdd(1, .acquire);
}

fn leave(file: *File) void {
    _ = file.users.fetchSub(1, .release);
}

/// Closes files that nobody uses, those that were not used for longest, until the others have at most `spare` bytes.
fn closeUnused(spare: usize) void {
    lock.lockUncancelable(io);
    defer lock.unlock(io);
    var kept: usize = 0;
    var it = files.first;
    while (it) |node| : (it = node.next) {
        const file: *File = .of(node);
        if (!file.lock.tryLock()) continue; // somebody reads it
        defer file.lock.unlock(io);
        if (file.users.load(.monotonic) != 1) continue;
        const size = file.field.memory();
        if (kept == 0 or kept + size <= spare) {
            kept += size;
        } else if (file.users.cmpxchgStrong(1, 0, .acquire, .monotonic) == null) file.field.close(pages);
    }
}

/// Mass in kg, center in metres, and the inertia about it in kg m², in the order of MuJoCo's fullinertia: xx, yy, zz, xy,
/// xz, yz. All in the axes of the file. `voxel` is in metres, `density` in kg/m³.
fn massOf(inside: *const Moments, voxel: f64, density: f64) [10]f64 {
    const kg = density * voxel * voxel * voxel;
    var out: [10]f64 = undefined;
    out[0] = kg * inside.volume;
    out[1..4].* = inside.center() * @as(@Vector(3, f64), @splat(voxel));
    out[4..10].* = inside.inertia();
    for (out[4..10]) |*x| x.* *= kg * voxel * voxel;
    return out;
}

/// A model with only this solid, in a body "shape", and with its mass, as MuJoCo gets the mass of an SDF plugin wrong.
/// The geom's own origin is the center of mass, see plugin.c, and the body's that of the file.
fn writeModel(to: *Io.Writer, path: []const u8, inside: *const Moments, voxel: f64, density: f64) !void {
    try to.writeAll(
        \\<mujoco>
        \\  <extension>
        \\    <plugin plugin="picovdb.sdf">
        \\      <instance name="shape">
        \\        <config key="file" value="
    );
    for (path) |letter| switch (letter) {
        '&' => try to.writeAll("&amp;"),
        '<' => try to.writeAll("&lt;"),
        '"' => try to.writeAll("&quot;"),
        '\t', '\n', '\r' => try to.print("&#{d};", .{letter}), // otherwise they are read as spaces
        else => try to.writeByte(letter),
    };
    const mass = massOf(inside, voxel, density);
    // Zig writes as many digits as it takes to read the same number again, with a point in every language.
    try to.print(
        \\"/>
        \\        <config key="voxel" value="{d}"/>
        \\        <config key="x" value="{d}"/>
        \\        <config key="y" value="{d}"/>
        \\        <config key="z" value="{d}"/>
        \\      </instance>
        \\    </plugin>
        \\  </extension>
        \\  <asset>
        \\    <mesh name="shape"><plugin instance="shape"/></mesh>
        \\  </asset>
        \\  <worldbody>
        \\    <body name="shape">
        \\      <inertial mass="{d}" pos="{d} {d} {d}" fullinertia="{d} {d} {d} {d} {d} {d}"/>
        \\      <geom name="shape" type="sdf" mesh="shape" pos="{d} {d} {d}"><plugin instance="shape"/></geom>
        \\    </body>
        \\  </worldbody>
        \\</mujoco>
        \\
    , .{
        voxel,   mass[1], mass[2], mass[3],
        mass[0], mass[1], mass[2], mass[3],
        mass[4], mass[5], mass[6], mass[7],
        mass[8], mass[9], mass[1], mass[2],
        mass[3],
    });
    try to.writeByte(0);
}

fn reasonOf(err: anyerror) [*:0]const u8 {
    return switch (err) {
        error.FileNotFound, error.NotDir => "there is no such file",
        error.NotAFile => "it isn't a file",
        error.AccessDenied, error.PermissionDenied => "it may not be read",
        error.SymLinkLoop => "it is a link that leads back to itself",
        error.NameTooLong => "its path is too long",
        error.NotPicoVDB => "it isn't a .pvdb file",
        error.UnsupportedVersion => "it is from another version of PicoVDB",
        error.UnsupportedGrid => "it holds something other than the distances to a surface",
        error.InvalidData => "it is damaged",
        error.SeveralModels => "it holds more than one model",
        error.NarrowBand => "its distances end less than 2.5 voxels from the surface, see picovdb mesh --width",
        error.NoSurface => "it holds nothing, or only what is thinner than a voxel",
        error.FileChanged => "it was replaced while a model was made from it",
        error.OutOfMemory => "there isn't enough memory",
        else => @errorName(err),
    };
}

// --- For plugin.c, which says what they do ---

fn fileOpen(path: [*:0]const u8, compiles: bool, file: **File) callconv(.c) ?[*:0]const u8 {
    file.* = open(std.mem.span(path), if (compiles) WAITING else SPARE) catch |err| return reasonOf(err);
    return null;
}

fn fileUse(file: *File) callconv(.c) ?[*:0]const u8 {
    use(file) catch |err| return reasonOf(err);
    return null;
}

fn fileLeave(file: *File) callconv(.c) void {
    leave(file);
}

fn filesCloseUnused() callconv(.c) void {
    closeUnused(SPARE);
}

fn fileBox(file: *const File, low: *[3]f64, high: *[3]f64) callconv(.c) void {
    low.*, high.* = file.inside.box();
}

fn fileDistance(file: *const File, point: *const [3]f64) callconv(.c) f64 {
    return file.field.at(point.*).distance;
}

fn fileSlope(file: *const File, point: *const [3]f64, slope: *[3]f64) callconv(.c) void {
    slope.* = file.field.at(point.*).slope;
}

fn fileMass(file: *const File, voxel: f64, density: f64, out: *[10]f64) callconv(.c) void {
    out.* = massOf(&file.inside, voxel, density);
}

fn fileModel(file: *const File, voxel: f64, density: f64, text: [*]u8, size: usize) callconv(.c) bool {
    var to: Io.Writer = .fixed(text[0..size]);
    writeModel(&to, file.path, &file.inside, voxel, density) catch return false;
    return true;
}

fn numberOf(text: [*:0]const u8) callconv(.c) f64 {
    return std.fmt.parseFloat(f64, std.mem.trim(u8, std.mem.span(text), " ")) catch std.math.nan(f64);
}

comptime {
    if (!builtin.is_test) for (.{
        .{ "file_open", &fileOpen },
        .{ "file_use", &fileUse },
        .{ "file_leave", &fileLeave },
        .{ "files_close_unused", &filesCloseUnused },
        .{ "file_box", &fileBox },
        .{ "file_distance", &fileDistance },
        .{ "file_slope", &fileSlope },
        .{ "file_mass", &fileMass },
        .{ "file_model", &fileModel },
        .{ "number_of", &numberOf },
    }) |f| @export(f[1], .{ .name = f[0], .visibility = .hidden });
}

// --- Tests, without MuJoCo ---

const testing = std.testing;
const V = @Vector(3, f64);

/// Closes all files and forgets them. Nobody may use one, or ask for one that was opened before.
fn closeAll() void {
    while (files.popFirst()) |node| {
        const file: *File = .of(node);
        file.field.close(pages);
        gpa.free(file.path);
        gpa.destroy(file);
    }
}

fn Ball(comptime radius: f64) type {
    return struct {
        fn distance(p: V) f64 {
            return @sqrt(@reduce(.Add, p * p)) - radius;
        }
    };
}

/// A folder with two .pvdb files: small, a ball of radius 9.3, and large, one of 15.3.
const Folder = struct {
    tmp: testing.TmpDir,
    names: [2][:0]u8,

    fn init() !Folder {
        var tmp = testing.tmpDir(.{});
        errdefer tmp.cleanup();
        inline for (.{ "small", "large" }, .{ 9.3, 15.3 }) |name, radius| {
            const bytes = try @import("field.zig").fileOf(Ball(radius).distance, .u16);
            defer gpa.free(bytes);
            try tmp.dir.writeFile(io, .{ .sub_path = name, .data = bytes });
        }
        const small = try tmp.dir.realPathFileAlloc(io, "small", gpa);
        errdefer gpa.free(small);
        return .{ .tmp = tmp, .names = .{ small, try tmp.dir.realPathFileAlloc(io, "large", gpa) } };
    }

    fn deinit(self: *Folder) void {
        for (self.names) |name| gpa.free(name);
        self.tmp.cleanup();
    }
};

/// The file has the ball of this radius. Asks close to the surface, as in the middle a field isn't exact, and not on it,
/// as a closed field says 0.
fn expectBall(radius: f64, file: *const File) !void {
    try testing.expectApproxEqAbs(1, file.field.at(.{ radius + 1, 0, 0 }).distance, 0.1);
}

test "a file is open once, under each of its names, until it is replaced" {
    var folder: Folder = try .init();
    defer folder.deinit();
    defer closeAll();
    const small, const large = folder.names;
    const first = try open(small, WAITING);
    try use(first);
    try testing.expectEqual(first, try open(small, WAITING));
    try folder.tmp.dir.symLink(io, small, "link", .{});
    const link = try std.fmt.allocPrint(gpa, "{s}/../{s}/link", .{ std.fs.path.dirname(small).?, std.fs.path.basename(std.fs.path.dirname(small).?) });
    defer gpa.free(link);
    try testing.expectEqual(first, try open(link, WAITING));

    // Those who use the old one keep it.
    try Io.Dir.cwd().copyFile(large, Io.Dir.cwd(), small, io, .{});
    const second = try open(small, WAITING);
    try use(second);
    try testing.expect(first != second);
    try expectBall(9.3, first);
    try expectBall(15.3, second);

    // Nothing of the old one is left to be read again.
    leave(first);
    leave(second);
    closeUnused(0);
    try testing.expectError(error.FileChanged, use(first));
}

test "a copy with the size and the time of a file is another file" {
    var folder: Folder = try .init();
    defer folder.deinit();
    defer closeAll();
    const dir = folder.tmp.dir;
    const bytes = try dir.readFileAlloc(io, "small", gpa, .unlimited);
    defer gpa.free(bytes);
    const time = (try dir.statFile(io, "small", .{})).mtime;
    const first = try open(folder.names[0], WAITING);
    var last = first;
    for ([_][]const u8{ "small", "new" }) |name| { // cp writes into the file, and rsync puts a new one in its place
        try dir.writeFile(io, .{ .sub_path = name, .data = bytes });
        try dir.setTimestamps(io, name, .{ .modify_timestamp = .{ .new = time } });
        if (!std.mem.eql(u8, name, "small")) try dir.rename(name, dir, "small", io);
        const next = try open(folder.names[0], WAITING);
        try testing.expect(next != last);
        last = next;
    }
    closeUnused(0);
    try testing.expectError(error.FileChanged, use(first)); // the copy isn't read in its place
}

test "files that nobody uses are closed, but for the last ones, and read again" {
    var folder: Folder = try .init();
    defer folder.deinit();
    defer closeAll();
    const small = try open(folder.names[0], WAITING);
    const large = try open(folder.names[1], WAITING);
    const isOpen = struct {
        fn isOpen(file: *const File) bool {
            return file.users.load(.monotonic) > 0;
        }
    }.isOpen;
    closeUnused(small.field.memory() + large.field.memory());
    try testing.expect(isOpen(small) and isOpen(large));
    try testing.expectEqual(large, try open(folder.names[1], 0)); // it is open, so nothing has to make room for it
    try testing.expect(isOpen(small));
    closeUnused(large.field.memory());
    try testing.expect(!isOpen(small) and isOpen(large));
    closeUnused(0); // the last one always stays
    try testing.expect(isOpen(large));

    try use(small); // read again
    try expectBall(9.3, small);
    try testing.expectEqual(small, try open(folder.names[0], WAITING));
    closeUnused(0); // one is in use, and the other is the last of the rest
    try testing.expect(isOpen(small) and isOpen(large));
    leave(small);
    closeUnused(0);
    try testing.expect(isOpen(small) and !isOpen(large));
}

test "a thousand models" {
    var folder: Folder = try .init();
    defer folder.deinit();
    defer closeAll();
    for (0..1000) |n| {
        const file = try open(folder.names[n % 2], WAITING);
        for (0..2) |_| { // the mjData of the compiler, and that of the user
            try use(file);
            leave(file);
            closeUnused(0);
        }
    }
    try testing.expectEqual(2, files.len());
}

test "threads that use a file while others close it" {
    var folder: Folder = try .init();
    defer folder.deinit();
    defer closeAll();
    // The one opened last always stays, so it is the small one that is closed and read again.
    const both: [2]*File = .{ try open(folder.names[0], WAITING), try open(folder.names[1], WAITING) };
    var wrong: std.atomic.Value(u32) = .init(0);
    var threads: [4]std.Thread = undefined;
    for (&threads) |*thread| thread.* = try .spawn(.{}, struct {
        fn run(pair: *const [2]*File, count: *std.atomic.Value(u32)) void {
            for (0..100) |n| work(pair[n % 2], ([2]f64{ 9.3, 15.3 })[n % 2]) catch {
                _ = count.fetchAdd(1, .monotonic);
            };
        }
        fn work(file: *File, radius: f64) !void {
            try use(file);
            defer closeUnused(0);
            defer leave(file);
            for (0..2000) |_| try expectBall(radius, file); // so long that another one is likely to close it meanwhile
        }
    }.run, .{ &both, &wrong });
    for (threads) |thread| thread.join();
    try testing.expectEqual(0, wrong.load(.monotonic));
}

test "a file that is being read stops nobody who needs another" {
    var folder: Folder = try .init();
    defer folder.deinit();
    defer closeAll();
    const large, const small = .{ try open(folder.names[1], WAITING), try open(folder.names[0], WAITING) };
    closeUnused(0); // the large one
    // As a thread that reads the small one, which takes long.
    small.lock.lockUncancelable(io);
    defer small.lock.unlock(io);
    try use(large); // read again
    leave(large);
    try testing.expectEqual(large, try open(folder.names[1], WAITING));
    closeUnused(0);
    try testing.expectEqual(2, files.len());
}

test "threads that open one new file read it once" {
    var folder: Folder = try .init();
    defer folder.deinit();
    defer closeAll();
    var found: [4]?*File = @splat(null);
    var threads: [4]std.Thread = undefined;
    for (&threads, &found) |*thread, *to| thread.* = try .spawn(.{}, struct {
        fn run(path: []const u8, out: *?*File) void {
            out.* = open(path, WAITING) catch null;
        }
    }.run, .{ folder.names[1], to });
    for (threads) |thread| thread.join();
    try testing.expectEqual(1, files.len());
    for (found) |file| try testing.expectEqual(File.of(files.first.?), file.?);
    try testing.expectEqual(1, found[0].?.users.load(.monotonic));
    try expectBall(15.3, found[0].?);
}

test "files that can't be used" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    defer closeAll();
    try tmp.dir.writeFile(io, .{ .sub_path = "text", .data = "no .pvdb" });
    const text = try tmp.dir.realPathFileAlloc(io, "text", gpa);
    defer gpa.free(text);
    try testing.expectError(error.NotPicoVDB, open(text, WAITING));
    try testing.expectError(error.NotAFile, open(std.fs.path.dirname(text).?, WAITING));
    try testing.expectError(error.FileNotFound, open("nowhere.pvdb", WAITING));
    try testing.expectError(error.FileNotFound, open("", WAITING));
    try testing.expectError(error.NameTooLong, open(&@as([5000]u8, @splat('a')), WAITING));
    try tmp.dir.symLink(io, "loop", "loop", .{});
    const loop = try std.fmt.allocPrint(gpa, "{s}/loop", .{std.fs.path.dirname(text).?});
    defer gpa.free(loop);
    try testing.expectError(error.SymLinkLoop, open(loop, WAITING));

    // Only the text was a file at all. It isn't open, and is tried again.
    try testing.expectEqual(1, files.len());
    try testing.expectEqual(0, File.of(files.first.?).users.load(.monotonic));
    try testing.expectError(error.NotPicoVDB, open(text, WAITING));
    try testing.expectEqual(1, files.len());
}

test "a model with the shape and its mass" {
    // Two voxels side by side, of 1 kg each: at 0, 0, 0 and 1, 0, 0.
    const pair: Moments = .{
        .volume = 2,
        .first = .{ 1, 0, 0 },
        .second = .{ 1 + 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 0, 0, 0 },
        .low = .{ 0, 0, 0 },
        .high = .{ 1, 0, 0 },
    };
    const mass = massOf(&pair, 0.5, 8);
    try testing.expectEqual([4]f64{ 2, 0.25, 0, 0 }, mass[0..4].*);
    // Of a bar of 1 x 0.5 x 0.5 m, mass / 12 times the squares of the sides across the axis.
    for ([6]f64{ 2.0 / 12.0 * 0.5, 2.0 / 12.0 * 1.25, 2.0 / 12.0 * 1.25, 0, 0, 0 }, mass[4..10]) |right, own| try testing.expectApproxEqAbs(right, own, 1e-12);

    var text: [4096]u8 = undefined;
    var to: Io.Writer = .fixed(&text);
    try writeModel(&to, "/a & \"b\"/<c>'\n.pvdb", &pair, 0.5, 8);
    for ([_][]const u8{ "value=\"/a &amp; &quot;b&quot;/&lt;c>'&#10;.pvdb\"", "key=\"voxel\" value=\"0.5\"", "key=\"x\" value=\"0.25\"", "mass=\"2\" pos=\"0.25 0 0\" fullinertia=\"0.08333", "mesh=\"shape\" pos=\"0.25 0 0\"" }) |part| {
        try testing.expect(std.mem.find(u8, to.buffered(), part) != null);
    }
    to = .fixed(text[0..500]);
    try testing.expectError(error.WriteFailed, writeModel(&to, "/a.pvdb", &pair, 0.5, 8));
}

test "text to a number" {
    try testing.expectEqual(0.005, numberOf(" 5e-3 "));
    for ([_][:0]const u8{ "", "5 mm", "0,005", "abc" }) |text| try testing.expect(std.math.isNan(numberOf(text)));
}

test {
    _ = @import("field.zig");
}
