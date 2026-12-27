//! A .pvdb file as distances at any point, and its mass. All lengths are in voxels here. The tests check it against
//! formulas.
//!
//! Nothing changes a Field after open, and a lookup keeps nothing, so any number of threads may ask at once.

const std = @import("std");
const picovdb = @import("picovdb");
const Allocator = std.mem.Allocator;
const V = @Vector(3, f64);

pub const Answer = struct { distance: f64, slope: V };

pub const Field = struct {
    /// The grid at full resolution, then ever coarser ones, each with voxels of twice the size.
    file: picovdb.File = .{},
    /// 9 x 9 x 9 values for each leaf: its own 8 x 8 x 8 and the first ones of the next leaves. So the 8 values
    /// around a point are always in one place.
    bricks: []f32 = &.{},
    /// Volume, inertia and the box of the solid.
    inside: Moments = .{},

    const BRICK = 9 * 9 * 9;
    /// Points further out count as this far.
    const FAR = 1e9;

    /// Reads a file with one solid. Besides what the library says of a bad file:
    ///   SeveralModels  the file has more than one
    ///   NarrowBand     distances are known for less than 2.5 voxels from the surface, too few for a coarser level
    ///   NoSurface      nothing is inside: empty, or so thin that it fell between the voxels
    ///   InvalidData    also for values that are no numbers
    pub fn open(gpa: Allocator, bytes: []const u8) !Field {
        var self: Field = .{};
        errdefer self.close(gpa);
        var model: picovdb.Model = model: {
            var file = try picovdb.decode(gpa, bytes);
            defer file.deinit(gpa);
            if (file.names.items.len == 0) return error.NoSurface;
            if (file.names.items.len > 1) return error.SeveralModels; // grids has the coarser levels too
            const band = file.grids.items[0].outside;
            if (!(band > 0 and band < 1e6)) return error.InvalidData;
            if (band < 2.5) return error.NarrowBand;
            break :model try .open(gpa, &file, 0, null); // UnsupportedGrid if it is fog
        };
        defer model.deinit();
        // The levels in the file stop at 128 voxels across. Beyond the band of the last one there is no direction, so
        // here they go on until that band is as long as half of the diagonal of the box.
        try model.save(gpa, &self.file, "");
        const all = self.file.grids.items[0];
        self.inside = .of(&self.file, &all);
        if (self.inside.volume == 0 or self.inside.low[0] > self.inside.high[0]) return error.NoSurface;
        for (self.inside.low, self.inside.high) |a, b| if (a < -FAR / 2 or b > FAR / 2) return error.InvalidData;
        const low, const high = self.box();
        var reach: f64 = all.outside;
        while (reach < lengthOf(high - low) / 2) : (reach *= 2) {
            var half: picovdb.Model = try .create(gpa, @fromBackingInt(@intCast(all.format)), all.outside);
            {
                errdefer half.deinit();
                try half.combine(&model, &.{ .scale = 0.5, .rotation = .{ 0, 0, 0, 1 }, .move = @splat(0) }, .@"union");
            }
            model.deinit();
            model = half;
            if (model.file.leaves.items.len == 0) break; // too thin to show at this size
            try model.save(gpa, &self.file, "");
        }
        try self.unpack(gpa);
        return self;
    }

    pub fn close(self: *Field, gpa: Allocator) void {
        gpa.free(self.bricks);
        self.file.deinit(gpa);
        self.* = .{};
    }

    /// How many bytes it takes.
    pub fn memory(self: *const Field) usize {
        var sum = std.mem.sliceAsBytes(self.bricks).len;
        inline for (.{ "grids", "roots", "uppers", "lowers", "leaves", "values" }) |array| {
            sum += std.mem.sliceAsBytes(@field(self.file, array).allocatedSlice()).len;
        }
        return sum;
    }

    /// As Moments.box.
    pub fn box(self: *const Field) [2]V {
        return self.inside.box();
    }

    fn unpack(self: *Field, gpa: Allocator) !void {
        self.bricks = try gpa.alloc(f32, self.file.leaves.items.len * BRICK);
        for (self.file.grids.items) |*grid| {
            var tree: picovdb.Accessor = .init(&self.file, grid);
            for (self.file.roots.items[grid.upper_start..][0..grid.upper_count], self.file.uppers.items[grid.upper_start..][0..grid.upper_count]) |root, *upper| {
                const origin = picovdb.keyToCoord(root.key);
                for (self.file.lowers.items[upper.lower_base..][0..childrenOf(&upper.words)]) |*lower| {
                    const region = picovdb.slotOrigin(origin, lower.slot, 7, 5);
                    for (lower.leaf_base..lower.leaf_base + childrenOf(&lower.words)) |leaf| {
                        const first = picovdb.slotOrigin(region, self.file.leaves.items[leaf].slot, 3, 4);
                        for (self.bricks[leaf * BRICK ..][0..BRICK], 0..) |*to, n| {
                            const i: i32 = @intCast(n);
                            to.* = tree.getValue(.{ first[0] + @divTrunc(i, 81), first[1] + @rem(@divTrunc(i, 9), 9), first[2] + @rem(i, 9) });
                            if (!(@abs(to.*) < 1e6)) return error.InvalidData; // also what is no number
                        }
                    }
                }
            }
        }
    }

    fn childrenOf(words: []const picovdb.MaskWord) u32 {
        const last = words[words.len - 1];
        return (last.counts >> 16) + @popCount(last.state & last.value);
    }

    /// The distance to the surface, below 0 inside, and the way it grows. The distance never jumps, also far
    /// outside. Any point will do: MuJoCo asks for NaN when the state of a model is bad, which here is far away.
    pub fn at(self: *const Field, point: V) Answer {
        const p = @max(@min(point, splat(FAR)), splat(-FAR)); // of a NaN and a number both take the number
        const low, const high = self.box();
        const q = @min(@max(p, low), high);
        const here = self.inLevels(p);
        const way = lengthOf(p - q);
        if (way == 0) return here;
        // The box is convex and has the whole surface in it, so the surface is at least `least` away. And it is at
        // most the way to q and on from there.
        const edge = self.inLevels(q);
        const on = @max(edge.distance, 0); // below 0 only in a damaged file
        const least = @sqrt(way * way + on * on);
        const most = way + on;
        // Beyond the band of the last level its values are all the same, without a slope.
        if (least <= here.distance and here.distance <= most and lengthOf(here.slope) > 0.5) return here;
        return .{ .distance = @min(@max(here.distance, least), most), .slope = unit(p - q + splat(on) * unit(edge.slope)) };
    }

    /// Each level goes over into the next by its own value, from 1 to 0.1 of its voxels before the end of its band.
    fn inLevels(self: *const Field, p: V) Answer {
        const band: f64 = self.file.grids.items[0].outside;
        var out: Answer = .{ .distance = 0, .slope = @splat(0) };
        var left: f64 = 1;
        var voxel: f64 = 1;
        for (self.file.grids.items, 1..) |*grid, n| {
            const own = self.inLevel(grid, p / splat(voxel));
            const part = left * if (n == self.file.grids.items.len) 1 else std.math.clamp((band - 0.1 - @abs(own.distance)) / 0.9, 0, 1);
            out.distance += part * own.distance * voxel;
            // Without the slope of the weights: with it the direction is no better, and the length up to 2.4 and not 1.4.
            out.slope += splat(part) * own.slope;
            left -= part;
            if (left <= 0) break;
            voxel *= 2;
        }
        return out;
    }

    /// Between the 8 values around a point of one level, in its voxels.
    fn inLevel(self: *const Field, grid: *const picovdb.Grid, p: V) Answer {
        const low = @floor(p);
        const t: @Vector(3, f32) = @floatCast(p - low);
        const first: [3]i32 = .{ @intFromFloat(low[0]), @intFromFloat(low[1]), @intFromFloat(low[2]) };
        var tree: picovdb.Accessor = .init(&self.file, grid);
        _ = tree.get(first);
        var v: [8]f32 = undefined; // x first
        if (tree.leaf != picovdb.NONE) {
            const o = @as(usize, tree.leaf) * BRICK + @as(usize, @intCast((first[0] & 7) * 81 + (first[1] & 7) * 9 + (first[2] & 7)));
            const b = self.bricks;
            v = .{ b[o], b[o + 1], b[o + 9], b[o + 10], b[o + 81], b[o + 82], b[o + 90], b[o + 91] };
        } else for (&v, 0..) |*to, c| {
            const i: i32 = @intCast(c);
            to.* = tree.getValue(.{ first[0] + (i >> 2), first[1] + (i >> 1 & 1), first[2] + (i & 1) });
        }
        const lo: @Vector(4, f32) = v[0..4].*;
        const dx = @as(@Vector(4, f32), v[4..8].*) - lo;
        const x = lo + dx * @as(@Vector(4, f32), @splat(t[0]));
        const y0 = x[0] + (x[2] - x[0]) * t[1];
        const y1 = x[1] + (x[3] - x[1]) * t[1];
        const dx0 = dx[0] + (dx[2] - dx[0]) * t[1];
        const dx1 = dx[1] + (dx[3] - dx[1]) * t[1];
        const dy0 = x[2] - x[0];
        const dy1 = x[3] - x[1];
        return .{ .distance = y0 + (y1 - y0) * t[2], .slope = .{ dx0 + (dx1 - dx0) * t[2], dy0 + (dy1 - dy0) * t[2], y1 - y0 } };
    }
};

/// Volume, and the moments about the origin. A voxel is a cube around its sample, full by clamp(0.5 - distance, 0, 1).
pub const Moments = struct {
    volume: f64 = 0,
    first: V = @splat(0),
    /// xx, yy, zz, xy, xz, yz
    second: [6]f64 = @splat(0),
    /// The first and the last sample inside.
    low: [3]f64 = @splat(std.math.inf(f64)),
    high: [3]f64 = @splat(-std.math.inf(f64)),

    fn of(file: *const picovdb.File, grid: *const picovdb.Grid) Moments {
        var self: Moments = .{};
        for (file.roots.items[grid.upper_start..][0..grid.upper_count], file.uppers.items[grid.upper_start..][0..grid.upper_count]) |root, *upper| {
            const origin = picovdb.keyToCoord(root.key);
            var lower = upper.lower_base;
            for (upper.words, 0..) |word, w| {
                var slots = word.state; // nodes, and slots that are all inside
                while (slots != 0) : (slots &= slots - 1) {
                    const region = picovdb.slotOrigin(origin, @intCast(w * 32 + @ctz(slots)), 7, 5);
                    if (word.value & slots & -%slots == 0) {
                        self.add(region, 128, 1);
                        continue;
                    }
                    self.addLower(file, grid, &file.lowers.items[lower], region);
                    lower += 1;
                }
            }
        }
        return self;
    }

    fn addLower(self: *Moments, file: *const picovdb.File, grid: *const picovdb.Grid, lower: *const picovdb.Lower, region: [3]i32) void {
        var leaf = lower.leaf_base;
        for (lower.words, 0..) |word, w| {
            var slots = word.state;
            while (slots != 0) : (slots &= slots - 1) {
                const first = picovdb.slotOrigin(region, @intCast(w * 32 + @ctz(slots)), 3, 4);
                if (word.value & slots & -%slots == 0) {
                    self.add(first, 8, 1);
                    continue;
                }
                self.addLeaf(file, grid, &file.leaves.items[leaf], first);
                leaf += 1;
            }
        }
    }

    fn addLeaf(self: *Moments, file: *const picovdb.File, grid: *const picovdb.Grid, leaf: *const picovdb.Leaf, first: [3]i32) void {
        var index = leaf.value_base;
        for (leaf.words, 0..) |word, w| {
            var voxels = word.state | word.value;
            while (voxels != 0) : (voxels &= voxels - 1) {
                const ijk = picovdb.slotOrigin(first, @intCast(w * 32 + @ctz(voxels)), 0, 3);
                if (word.value & voxels & -%voxels == 0) {
                    self.add(ijk, 1, 1);
                    continue;
                }
                const part = std.math.clamp(0.5 - file.getValue(grid, index), 0, 1);
                index += 1;
                if (part > 0) self.add(ijk, 1, part);
            }
        }
    }

    /// A cube of `size` voxels a side, whose first sample is at `ijk`, full to a part.
    fn add(self: *Moments, ijk: [3]i32, size: f64, part: f64) void {
        const v = part * size * size * size;
        const m = V{ @floatFromInt(ijk[0]), @floatFromInt(ijk[1]), @floatFromInt(ijk[2]) } + splat((size - 1) / 2);
        const own = size * size / 12; // of a cube about its own middle
        if (part > 0.5) for (&self.low, &self.high, ijk) |*low, *high, i| {
            low.* = @min(low.*, @as(f64, @floatFromInt(i)));
            high.* = @max(high.*, @as(f64, @floatFromInt(i)) + size - 1);
        };
        self.volume += v;
        self.first += splat(v) * m;
        for (&self.second, [6]f64{ m[0] * m[0] + own, m[1] * m[1] + own, m[2] * m[2] + own, m[0] * m[1], m[0] * m[2], m[1] * m[2] }) |*to, x| to.* += v * x;
    }

    /// The box of the surface, up to a voxel too large on each side. The bounds in the file are those of the band.
    pub fn box(self: *const Moments) [2]V {
        return .{ @as(V, self.low) - splat(1), @as(V, self.high) + splat(1) };
    }

    pub fn center(self: *const Moments) V {
        return self.first / splat(self.volume);
    }

    /// About the center, in the order of MuJoCo's fullinertia: xx, yy, zz, xy, xz, yz. Times density and voxel^5.
    pub fn inertia(self: *const Moments) [6]f64 {
        const c = self.center();
        const s = self.second;
        const xx = s[0] - self.volume * c[0] * c[0];
        const yy = s[1] - self.volume * c[1] * c[1];
        const zz = s[2] - self.volume * c[2] * c[2];
        return .{ yy + zz, xx + zz, xx + yy, self.volume * c[0] * c[1] - s[3], self.volume * c[0] * c[2] - s[4], self.volume * c[1] * c[2] - s[5] };
    }
};

fn splat(x: f64) V {
    return @splat(x);
}
fn lengthOf(v: V) f64 {
    return @sqrt(@reduce(.Add, v * v));
}
fn unit(v: V) V {
    const length = lengthOf(v);
    return if (length > 1e-9) v / splat(length) else @splat(0);
}

// --- Against formulas ---

const C: V = .{ 20.37, -0.21, 0.43 };
const HALF: V = .{ 50.3, 40.6, 30.2 };
fn ball(p: V) f64 {
    return lengthOf(p - C) - 40.3;
}
fn box(p: V) f64 {
    const q = @abs(p - C) - HALF;
    return lengthOf(@max(q, splat(0))) + @min(@reduce(.Max, q), 0);
}

/// Half of a hollow ball with a round rim, with a wall of 8.
fn bowl(at: V) f64 {
    const p = at - C;
    const x = @sqrt(p[0] * p[0] + p[2] * p[2]);
    return (if (p[1] > 0) @sqrt((x - 60) * (x - 60) + p[1] * p[1]) else @abs(@sqrt(x * x + p[1] * p[1]) - 60)) - 4;
}

/// A .pvdb file of a shape between -100 and 100 voxels. For tests, those of files.zig too.
pub fn fileOf(comptime f: fn (V) f64, format: picovdb.Format) ![]const u8 {
    const gpa = std.testing.allocator;
    const Own = struct {
        fn distances(_: *const picovdb.Shape, origin: *const [3]f32, step: f32, out: *[512]f32) callconv(.c) i32 {
            for (out, 0..) |*to, n| {
                const s: V = .{ @floatFromInt(n >> 6), @floatFromInt(n >> 3 & 7), @floatFromInt(n & 7) };
                to.* = @floatCast(f(V{ origin[0], origin[1], origin[2] } + splat(step) * s));
            }
            return 0;
        }
    };
    var model: picovdb.Model = try .create(gpa, format, 3);
    defer model.deinit();
    try model.combineShape(&.{ .distances = @ptrCast(&Own.distances), .min = @splat(-100), .max = @splat(100) }, @splat(0), .@"union");
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    try model.save(gpa, &file, "a");
    return picovdb.encode(gpa, .{}, &file, .gzip);
}

fn check(comptime f: fn (V) f64, format: picovdb.Format, mass: ?struct { volume: f64, inertia: [3]f64 }) !void {
    const gpa = std.testing.allocator;
    const bytes = try fileOf(f, format);
    defer gpa.free(bytes);
    var field: Field = try .open(gpa, bytes);
    defer field.close(gpa);

    // The limits are what was measured, with some room. The worst places are over the edges of the box, and far
    // out over the hollow of the bowl. Within a voxel the ball is off by 0.006 and the bowl by 0.04.
    var random_state: std.Random.DefaultPrng = .init(1);
    const random = random_state.random();
    for (0..100_000) |_| {
        const p = C + (V{ random.float(f64), random.float(f64), random.float(f64) } - splat(0.5)) * splat(400);
        const truth = f(p);
        if (truth < -3) continue; // deep inside the levels are poor
        const own = field.at(p);
        const off = @abs(own.distance - truth);
        const most: f64 = if (truth < -1) 0.8 else if (truth < 1) 0.35 else if (truth < 3) 1.1 else 5 + 0.3 * truth;
        if (off > most) {
            std.debug.print("at {any}: {d:.3}, and the truth is {d:.3}\n", .{ p, own.distance, truth });
            return error.TestUnexpectedResult;
        }
        const slope = lengthOf(own.slope);
        if (truth > 0 and (slope < 0.1 or slope > 1.45)) {
            std.debug.print("at {any}, {d:.3} away: a slope of {d:.3}\n", .{ p, truth, slope });
            return error.TestUnexpectedResult;
        }
    }
    // The box has all the solid in it, and isn't much larger.
    const low, const high = field.box();
    var least: V = C;
    var most: V = C;
    for (0..200_000) |_| {
        const p = C + (V{ random.float(f64), random.float(f64), random.float(f64) } - splat(0.5)) * splat(140);
        if (f(p) > 0) continue;
        least = @min(least, p);
        most = @max(most, p);
    }
    try std.testing.expect(@reduce(.And, low <= least) and @reduce(.And, least - low < splat(5)));
    try std.testing.expect(@reduce(.And, high >= most) and @reduce(.And, high - most < splat(5)));
    // No jumps on a line.
    for (0..40) |_| {
        const way = unit(V{ random.floatNorm(f64), random.floatNorm(f64), random.floatNorm(f64) });
        var before = field.at(C).distance;
        for (1..20_000) |n| {
            const now = field.at(C + way * splat(0.01 * @as(f64, @floatFromInt(n)))).distance;
            try std.testing.expect(@abs(now - before) < 0.02);
            before = now;
        }
    }
    const right = mass orelse return;
    const m = field.inside;
    try std.testing.expectApproxEqRel(right.volume, m.volume, 0.005);
    try std.testing.expect(lengthOf(m.center() - C) < 0.02);
    for (right.inertia, m.inertia()[0..3]) |a, b| try std.testing.expectApproxEqRel(a, b, 0.01);
    for (m.inertia()[3..6]) |x| try std.testing.expect(@abs(x) < 1e-3 * right.inertia[0]);
}

test "a ball" {
    const r = 40.3;
    const volume = 4.0 / 3.0 * std.math.pi * r * r * r;
    const i = 0.4 * volume * r * r;
    try check(ball, .f32, .{ .volume = volume, .inertia = @splat(i) });
}

test "a box" {
    const volume = 8 * HALF[0] * HALF[1] * HALF[2];
    const s = HALF * HALF;
    try check(box, .u16, .{ .volume = volume, .inertia = .{ volume / 3 * (s[1] + s[2]), volume / 3 * (s[0] + s[2]), volume / 3 * (s[0] + s[1]) } });
}

test "a bowl" {
    try check(bowl, .u16, null);
}

test "points that are far away or no numbers" {
    const gpa = std.testing.allocator;
    const bytes = try fileOf(ball, .u16);
    defer gpa.free(bytes);
    var field: Field = try .open(gpa, bytes);
    defer field.close(gpa);
    for ([_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64), 1e300, 3e9, -2147483648, 2147483647 }) |x| {
        for ([_]V{ .{ x, 1.5, 2.5 }, .{ 1.5, x, 2.5 }, .{ x, x, x } }) |p| {
            const own = field.at(p);
            try std.testing.expect(own.distance > 1e8 and own.distance < 1e10);
            try std.testing.expectApproxEqAbs(1, lengthOf(own.slope), 1e-6);
        }
    }
}

fn expectRefused(expected: anyerror, bytes: []const u8) !void {
    try std.testing.expectError(expected, Field.open(std.testing.allocator, bytes));
}

test "files that can't be used" {
    const gpa = std.testing.allocator;
    try expectRefused(error.NotPicoVDB, "no grid");
    var ends: std.ArrayList([]const u8) = .empty; // to free
    defer {
        for (ends.items) |bytes| gpa.free(bytes);
        ends.deinit(gpa);
    }
    const Made = struct {
        fn of(list: *std.ArrayList([]const u8), balls: []const f32, band: f32) ![]const u8 {
            var file: picovdb.File = .{};
            defer file.deinit(gpa);
            for (balls, 0..) |radius, n| {
                var model: picovdb.Model = try .create(gpa, .u16, band);
                defer model.deinit();
                const Ball = struct {
                    var r: f32 = 0;
                    fn distances(_: *const picovdb.Shape, origin: *const [3]f32, step: f32, out: *[512]f32) callconv(.c) i32 {
                        for (out, 0..) |*to, i| {
                            const at = V{ origin[0], origin[1], origin[2] } + splat(step) * V{ @floatFromInt(i >> 6), @floatFromInt(i >> 3 & 7), @floatFromInt(i & 7) };
                            to.* = @floatCast(lengthOf(at - splat(0.5)) - r);
                        }
                        return 0;
                    }
                };
                Ball.r = radius;
                if (radius > 0) try model.combineShape(&.{ .distances = @ptrCast(&Ball.distances), .min = @splat(-30), .max = @splat(30) }, @splat(0), .@"union");
                try model.save(gpa, &file, if (n == 0) "a" else "b");
            }
            const bytes = try picovdb.encode(gpa, .{}, &file, .none);
            errdefer gpa.free(bytes);
            try list.append(gpa, bytes);
            return bytes;
        }
    };
    try expectRefused(error.NoSurface, try Made.of(&ends, &.{0}, 3)); // empty
    try expectRefused(error.NoSurface, try Made.of(&ends, &.{0.3}, 3)); // between the voxels
    try expectRefused(error.SeveralModels, try Made.of(&ends, &.{ 6, 9 }, 3));
    try expectRefused(error.NarrowBand, try Made.of(&ends, &.{6}, 2));
    var wide: Field = try .open(gpa, try Made.of(&ends, &.{6}, 20));
    wide.close(gpa);

    // No memory at any place: an error, and nothing left behind.
    const good = try Made.of(&ends, &.{6}, 3);
    try std.testing.checkAllAllocationFailures(gpa, struct {
        fn run(own: Allocator, bytes: []const u8) !void {
            var field: Field = try .open(own, bytes);
            field.close(own);
        }
    }.run, .{good});

    // Damaged ones are refused, or give numbers.
    var state: std.Random.DefaultPrng = .init(1);
    const random = state.random();
    const bad = try gpa.alloc(u8, good.len);
    defer gpa.free(bad);
    for (0..1000) |_| {
        @memcpy(bad, good);
        for (0..random.intRangeAtMost(usize, 1, 4)) |_| bad[random.uintLessThan(usize, bad.len)] = random.int(u8);
        var field = Field.open(gpa, bad[0..if (random.boolean()) bad.len else random.uintAtMost(usize, bad.len)]) catch continue;
        defer field.close(gpa);
        for (0..50) |_| {
            const own = field.at((V{ random.float(f64), random.float(f64), random.float(f64) } - splat(0.5)) * splat(60));
            try std.testing.expect(std.math.isFinite(own.distance) and std.math.isFinite(lengthOf(own.slope)));
        }
    }
}
