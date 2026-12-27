const std = @import("std");

/// The plugin reads mjData, whose layout changes between versions. So it is for exactly this one,
/// which pyproject.toml names too.
const MUJOCO = "4.2.0";

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const picovdb = b.dependency("picovdb", .{ .target = target, .optimize = optimize });
    const root: std.Build.Module.CreateOptions = .{
        .root_source_file = b.path("src/files.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "picovdb", .module = picovdb.module("picovdb") }},
    };

    const tests = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(root) }));
    b.step("test", "Check the lookup, the mass and the table of files, without MuJoCo").dependOn(&tests.step);

    const command = b.addInstallArtifact(picovdb.artifact("picovdb"), .{});
    b.step("command", "Build the picovdb command, which makes the shapes for tests/run.py").dependOn(&command.step);

    const folder = b.option([]const u8, "mujoco", "The folder of the Python package mujoco " ++ MUJOCO ++ ", which has the headers and the library") orelse {
        b.getInstallStep().dependOn(&b.addFail("the plugin needs -Dmujoco=<folder of the Python package mujoco " ++ MUJOCO ++ ">").step);
        return;
    };
    const module = b.createModule(root);
    module.strip = b.option(bool, "strip", "Leave out the debug info. A crash message then says what went wrong, but not where");
    module.addCSourceFile(.{ .file = b.path("src/plugin.c"), .flags = &.{ "-std=c11", "-Wall", "-Wextra", "-Wno-unused-parameter" } });
    module.addSystemIncludePath(.{ .cwd_relative = b.pathJoin(&.{ folder, "include" }) });
    module.addObjectFile(.{ .cwd_relative = b.pathJoin(&.{ folder, switch (target.result.os.tag) {
        .macos => "libmujoco." ++ MUJOCO ++ ".dylib",
        else => "libmujoco.so." ++ MUJOCO,
    } }) });
    // Both go into one folder, which is the Python package.
    const package: std.Build.InstallDir = .{ .custom = "picovdb_mujoco" };
    const library = b.addLibrary(.{ .name = "picovdb_mujoco", .linkage = .dynamic, .root_module = module });
    b.getInstallStep().dependOn(&b.addInstallArtifact(library, .{ .dest_dir = .{ .override = package } }).step);
    b.installDirectory(.{ .source_dir = b.path("python/picovdb_mujoco"), .install_dir = package, .install_subdir = "", .include_extensions = &.{".py"} });
}
