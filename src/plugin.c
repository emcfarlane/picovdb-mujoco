// The MuJoCo plugin "picovdb.sdf": a .pvdb file as the shape of a geom of the type "sdf". Its settings:
//   file   the path of the .pvdb file. MuJoCo doesn't resolve it, so it counts from the working directory
//   voxel  metres for each voxel, as a .pvdb file has no unit
//   x y z  the point of the file, in metres, that is the origin of the geom. Left out, it is the origin of the file.
//          It should be the centre of mass, and the pos of the geom the same: MuJoCo drops contacts with a plane that are
//          above the origin of the geom (mjc_PlaneConvex), so a thing with its origin under its foot sinks in and shakes
//
// Also the import of a .pvdb file as a whole model, which has the mass too, and the functions for Python.
//
// Several threads call these functions at the same time, also for one mjData. So nothing here changes after init.
#include <math.h>
#include <mujoco/mujoco.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// --- From files.zig. Lengths are in voxels ---
typedef struct File File;
// Finds a file or opens it. The same file always has the same address. If a model with it will be compiled, more files stay
// open that nobody uses yet, as it may have several. Returns NULL, or what is wrong with it.
const char* file_open(const char* path, bool compiles, File** file);
// Needed before a distance or a slope, and file_leave after the last one. Reads the file again if it was closed
// since file_open. Returns NULL, or what is wrong with it.
const char* file_use(File* file);
void file_leave(File* file);
// Closes files that nobody uses, but for the last ones.
void files_close_unused(void);
void file_box(const File* file, double low[3], double high[3]);
double file_distance(const File* file, const double point[3]);
void file_slope(const File* file, const double point[3], double slope[3]);
// Mass in kg, centre in metres, and inertia about it: xx, yy, zz, xy, xz, yz. Metres for each voxel, and kg/m^3.
void file_mass(const File* file, double voxel, double density, double out[10]);
// Writes MJCF: a body "shape" with the file as its geom, and with its mass. Returns false if the text is too long.
bool file_model(const File* file, double voxel, double density, char* text, size_t size);
// Text to a number, or NaN if it holds anything else. In C this depends on the language of the program.
double number_of(const char* text);

#define NAME "picovdb.sdf"
enum { FILE_, VOXEL, ORIGIN, COUNT = ORIGIN + 3 };
static const char* const SETTINGS[COUNT] = {"file", "voxel", "x", "y", "z"};

typedef struct {
  File* file;
  double voxel, origin[3];
} Instance;

static double distance_of(const Instance* it, const mjtNum point[3]) {
  double at[3];
  for (int i = 0; i < 3; i++) at[i] = (point[i] + it->origin[i]) / it->voxel;
  return file_distance(it->file, at) * it->voxel;
}

static bool usable(double number) { return number > mjMINVAL && number < mjMAXVAL; }

// --- For the compiler, which has only a number for each setting ---

// A double keeps 53 bits, and an address has at most 48.
_Static_assert(sizeof(mjtNum) == 8, "a file is kept as its address in a mjtNum");
static Instance instance_of(const mjtNum numbers[]) {
  return (Instance){(File*)(uintptr_t)numbers[FILE_], numbers[VOXEL], {numbers[ORIGIN], numbers[ORIGIN + 1], numbers[ORIGIN + 2]}};
}

// Text to numbers, in the order of SETTINGS. What can't be used becomes NaN: then the compiler stops and names the setting.
static void attribute(mjtNum numbers[], const char* names[], const char* values[]) {
  File* file = NULL;
  const char* wrong = values[FILE_][0] ? file_open(values[FILE_], true, &file) : "it must be the path of a .pvdb file";
  if (wrong) mju_warning(NAME ": can't use the setting 'file', \"%s\": %s", values[FILE_], wrong);
  numbers[FILE_] = wrong ? NAN : (mjtNum)(uintptr_t)file;

  double voxel = number_of(values[VOXEL]);
  if (!usable(voxel)) mju_warning(NAME ": can't use the setting 'voxel', \"%s\": it must be the metres for each voxel, such as 0.005", values[VOXEL]);
  numbers[VOXEL] = usable(voxel) ? voxel : NAN;

  for (int i = ORIGIN; i < COUNT; i++) {
    numbers[i] = values[i][0] ? number_of(values[i]) : 0;
    if (fabs(numbers[i]) < mjMAXVAL) continue;
    mju_warning(NAME ": can't use the setting '%s', \"%s\": it must be a number of metres", SETTINGS[i], values[i]);
    numbers[i] = NAN;
  }
}

// Only the compiler calls this. Nobody says when it is done with a file, so another thread may close it between two points,
// and it may be replaced by then. No number can say that: the compiler takes NaN as outside, and a part of the shape would
// be missing without a word. But it catches errors, and stops with their text.
static mjtNum static_distance(const mjtNum point[3], const mjtNum* numbers) {
  Instance it = instance_of(numbers);
  const char* wrong = file_use(it.file);
  if (wrong) mju_error(NAME ": can't read a file again to make its mesh: %s", wrong);
  mjtNum distance = distance_of(&it, point);
  file_leave(it.file);
  return distance;
}

// The middle and the half sizes of the solid, seen from the origin of the geom.
static void box_of(const Instance* it, mjtNum box[6]) {
  double low[3], high[3];
  file_box(it->file, low, high);
  for (int i = 0; i < 3; i++) {
    box[i] = 0.5 * (low[i] + high[i]) * it->voxel - it->origin[i];
    box[i + 3] = 0.5 * (high[i] - low[i]) * it->voxel;
  }
}

// How far the samples are apart that MuJoCo takes in a box of these half sizes, for its mesh (LoadSDF in user_mesh.cc).
static mjtNum apart(const mjtNum half[3]) { return (half[0] + half[1] + half[2]) / 150; }

static void aabb(mjtNum box[6], const mjtNum* numbers) {
  Instance it = instance_of(numbers);
  box_of(&it, box);
  // The samples go from one side of the box to the other, and make a closed mesh only if the outermost ones are outside.
  // So one more on each side.
  mjtNum more = apart(box + 3);
  for (int i = 3; i < 6; i++) box[i] += more;
}

// --- For the simulation ---

// Whether the mesh of a geom is the one that MuJoCo makes from the file. For all shapes of the tests its points were at most
// 0.35 of the way between two samples off the surface, and its ends at most 9 samples short, where they are thin. The box
// of the file is up to a voxel too large itself.
static bool has_its_mesh(const mjModel* m, int geom, const Instance* it) {
  mjtNum box[6];
  box_of(it, box);
  mjtNum step = apart(box + 3);
  const mjtNum* own = m->geom_aabb + 6 * geom;
  for (int i = 0; i < 3; i++) {
    if (fabs(own[i] - box[i]) + fabs(own[i + 3] - box[i + 3]) > 10 * step + it->voxel) return false;
  }
  int mesh = m->geom_dataid[geom], count = m->mesh_vertnum[mesh];
  const float* points = m->mesh_vert + 3 * m->mesh_vertadr[mesh];
  for (int i = 0; i < count; i += 1 + count / 1000) {
    mjtNum point[3] = {points[3 * i], points[3 * i + 1], points[3 * i + 2]};
    if (fabs(distance_of(it, point)) > step) return false;
  }
  return true;
}

// Whether the origin of a geom is on the edge of its mesh or outside, see the settings at the top. A box is enough to find
// one at the foot, where most files have it that have it outside. A centre of mass is inside, also that of a bowl.
static bool has_origin_outside(const mjModel* m, int geom, const Instance* it) {
  const mjtNum *middle = m->geom_aabb + 6 * geom, *half = middle + 3;
  for (int i = 0; i < 3; i++) {
    if (half[i] - fabs(middle[i]) < fmin(it->voxel, 0.05 * half[i])) return true;
  }
  return false;
}

static bool may_touch_a_plane(const mjModel* m, int geom) {
  for (int i = 0; i < m->ngeom; i++) {
    if (m->geom_type[i] == mjGEOM_PLANE && ((m->geom_contype[geom] & m->geom_conaffinity[i]) || (m->geom_contype[i] & m->geom_conaffinity[geom]))) return true;
  }
  for (int i = 0; i < m->npair; i++) {  // which touch whatever their bits are
    int one = m->pair_geom1[i], two = m->pair_geom2[i];
    if ((one == geom && m->geom_type[two] == mjGEOM_PLANE) || (two == geom && m->geom_type[one] == mjGEOM_PLANE)) return true;
  }
  return false;
}

// Warns of what makes a model wrong without a word, once of each fault. The model runs all the same.
static void look_for_faults(const mjModel* m, int instance, const Instance* it) {
  const char* file = mj_getPluginConfig(m, instance, SETTINGS[FILE_]);
  int mesh = -1;
  bool no_sdf = false, other_mesh = false, outside = false;
  for (int i = 0; i < m->ngeom; i++) {
    if (m->geom_plugin[i] != instance) continue;
    if (m->geom_type[i] != mjGEOM_SDF) {
      if (!no_sdf) mju_warning(NAME ": a geom with the plugin for \"%s\" isn't of the type \"sdf\", so it doesn't have the shape of the file. Set type=\"sdf\"", file);
      no_sdf = true;
      continue;
    }
    if (!other_mesh && m->geom_dataid[i] != mesh) {
      mesh = m->geom_dataid[i];
      other_mesh = !has_its_mesh(m, i, it);
      if (other_mesh) mju_warning(NAME ": a geom has another mesh than MuJoCo makes from \"%s\", so contacts will be wrong. If the file was replaced, make the model again from the start, as its mass is that of the old file too. If not, the geom has the mesh of another instance, or the mesh has a refpos or refquat, or the file has parts that are thinner than a hundredth of the whole, which MuJoCo misses", file);
    }
    bool moves = m->body_dofnum[m->body_weldid[m->geom_bodyid[i]]];
    if (outside || !moves || !has_origin_outside(m, i, it) || !may_touch_a_plane(m, i)) continue;
    outside = true;
    double mass[10], step[3], pos[3];
    file_mass(it->file, it->voxel, 1, mass);
    for (int j = 0; j < 3; j++) step[j] = mass[1 + j] - it->origin[j];
    mju_rotVecQuat(pos, step, m->geom_quat + 4 * i);
    mju_addTo3(pos, m->geom_pos + 3 * i);
    mju_warning(NAME ": the origin of a geom isn't inside the shape of \"%s\", so it will sink into a plane on that side. Set x y z to the centre of mass, %.6g %.6g %.6g, and move each geom of this instance by %.6g %.6g %.6g along its own axes, which leaves the shape where it is. If it is in no <frame>, the pos of this one is then %.6g %.6g %.6g", file, mass[1], mass[2], mass[3], step[0], step[1], step[2], pos[0], pos[1], pos[2]);
  }
}

// A saved model comes without the compiler, so this looks at the settings again.
static int init(const mjModel* m, mjData* d, int instance) {
  const char* values[COUNT];
  mjtNum numbers[COUNT];
  for (int i = 0; i < COUNT; i++) values[i] = mj_getPluginConfig(m, instance, SETTINGS[i]);
  attribute(numbers, NULL, values);
  for (int i = 0; i < COUNT; i++) {
    if (isnan(numbers[i])) return -1;
  }
  Instance read = instance_of(numbers);
  const char* wrong = file_use(read.file);
  if (wrong) {
    mju_warning(NAME ": can't read \"%s\" again: %s", values[FILE_], wrong);
    return -1;
  }
  Instance* it = malloc(sizeof *it);
  if (!it) {
    file_leave(read.file);
    mju_warning(NAME ": there isn't enough memory");
    return -1;
  }
  *it = read;
  d->plugin_data[instance] = (uintptr_t)it;
  look_for_faults(m, instance, it);
  // Files are closed here, when all of this mjData are in use, and not when one is deleted. A model whose only mjData is
  // deleted may get another one, and would read its files again each time. And to delete one must not wait.
  for (int i = instance + 1; i < m->nplugin; i++) {
    if (m->plugin[i] == m->plugin[instance]) return 0;
  }
  files_close_unused();
  return 0;
}

static void destroy(mjData* d, int instance) {
  Instance* it = (Instance*)d->plugin_data[instance];
  if (!it) return;
  file_leave(it->file);
  free(it);
  d->plugin_data[instance] = 0;
}

// MuJoCo's batches go on when init fails. Then nothing touches the geom.
static mjtNum distance(const mjtNum point[3], const mjData* d, int instance) {
  const Instance* it = (const Instance*)d->plugin_data[instance];
  return it ? distance_of(it, point) : mjMAXVAL;
}

static void gradient(mjtNum slope[3], const mjtNum point[3], const mjData* d, int instance) {
  const Instance* it = (const Instance*)d->plugin_data[instance];
  if (!it) {
    mju_zero3(slope);
    return;
  }
  double at[3];
  for (int i = 0; i < 3; i++) at[i] = (point[i] + it->origin[i]) / it->voxel;
  file_slope(it->file, at, slope);
}

// MuJoCo needs these three, and there is nothing to do.
static int nstate(const mjModel* m, int instance) { return 0; }
static void reset(const mjModel* m, mjtNum* state, void* data, int instance) {}
static void compute(const mjModel* m, mjData* d, int instance, int capability) {}

// --- For Python and the import. All return NULL, or what is wrong ---
#define EXPORT __attribute__((visibility("default")))

static const char* open_solid(const char* path, double voxel, double density, bool compiles, File** file) {
  if (!usable(voxel)) return "voxel must be the metres for each voxel, such as 0.005";
  if (!usable(density)) return "density must be the kg for each cubic metre, such as 1000 for water";
  return file_open(path, compiles, file);
}

// Writes what file_mass says. For `compiles` see file_open.
EXPORT const char* picovdb_mass(const char* path, double voxel, double density, bool compiles, double out[10]) {
  File* file;
  const char* wrong = open_solid(path, voxel, density, compiles, &file);
  if (!wrong) file_mass(file, voxel, density, out);
  return wrong;
}

// Writes what file_model says.
EXPORT const char* picovdb_model(const char* path, double voxel, double density, bool compiles, char* text, size_t size) {
  File* file;
  const char* wrong = open_solid(path, voxel, density, compiles, &file);
  return wrong ? wrong : file_model(file, voxel, density, text, size) ? NULL : "its path is too long";
}

// --- Import: <asset><model content_type="model/pvdb" file="bowl.pvdb?voxel=0.005&amp;density=700"/></asset> ---
// The settings are in the name of the file, as MuJoCo has no other way to give any. It finds no file of that name, and
// then hands the name on as it is, with the folder of the model in front (mj_parse in user_api.cc).

static int can_decode(const mjResource* resource) { return strstr(resource->name, ".pvdb") != NULL; }

// Cuts the settings off the name and reads them. Returns NULL, or what is wrong, for which it may use `reason`.
static const char* read_name(char* name, double* voxel, double* density, char reason[100]) {
  char* next = strstr(name, ".pvdb?");
  if (next) {
    next += strlen(".pvdb");
    *next++ = 0;
  }
  *voxel = NAN;
  *density = 1000;  // as that of a geom
  bool had[2] = {false, false};
  while (next) {
    char* key = next;
    if ((next = strchr(key, '&'))) *next++ = 0;
    char* value = strchr(key, '=');
    if (value) *value++ = 0;
    int i = !strcmp(key, "voxel") ? 0 : !strcmp(key, "density") ? 1 : -1;
    const char* wrong = i < 0 ? "there is no setting '%.40s', only voxel and density" : !value ? "'%s' has no value" : had[i] ? "it has '%s' twice" : NULL;
    if (wrong) {
      snprintf(reason, 100, wrong, key);
      return reason;
    }
    had[i] = true;
    *(i ? density : voxel) = number_of(value);
  }
  return had[0] ? NULL : "a .pvdb has no unit, so add the metres for each voxel: <model content_type=\"model/pvdb\" file=\"bowl.pvdb?voxel=0.005\"/>";
}

// MuJoCo's virtual files can hide one on the disk. The simulation opens the file by its path, so it must be the same.
static bool on_disk(const char* path, const mjVFS* vfs) {
  mjResource* found = mju_openResource("", path, vfs, NULL, 0);
  mjResource* disk = mju_openResource("", path, NULL, NULL, 0);
  bool same = !found || (disk && !mju_isModifiedResource(found, disk->timestamp));
  mju_closeResource(found);
  mju_closeResource(disk);
  return same;
}

static mjSpec* decode(mjResource* resource, const mjVFS* vfs, char* error, int error_sz) {
  char* path = malloc(strlen(resource->name) + 1);
  if (!path) return NULL;
  strcpy(path, resource->name);
  double voxel, density;
  char reason[100], text[1 << 14];
  const char* wrong = read_name(path, &voxel, &density, reason);
  if (!wrong && !on_disk(path, vfs)) wrong = "it must be a file on the disk, and not one of MuJoCo's virtual files";
  if (!wrong) wrong = picovdb_model(path, voxel, density, true, text, sizeof text);
  free(path);
  if (!wrong) return mj_parseXMLString(text, vfs, error, error_sz);
  if (error) snprintf(error, error_sz, "can't use \"%s\": %s", resource->name, wrong);
  return NULL;
}

mjPLUGIN_LIB_INIT(picovdb) {
  // The place of plugin_data in mjData moves between versions. The name of MuJoCo's library has the version too, so this is
  // only for one that was renamed.
  if (mj_version() != mjVERSION_HEADER) {
    mju_warning(NAME ": this library is for MuJoCo %d and not for %d, so it does nothing", mjVERSION_HEADER, mj_version());
    return;
  }
  mjpPlugin plugin;
  mjp_defaultPlugin(&plugin);
  plugin.name = NAME;
  plugin.capabilityflags = mjPLUGIN_SDF;
  plugin.nattribute = COUNT;
  plugin.attributes = SETTINGS;
  plugin.nstate = nstate;
  plugin.init = init;
  plugin.destroy = destroy;
  plugin.reset = reset;
  plugin.compute = compute;
  plugin.sdf_distance = distance;
  plugin.sdf_gradient = gradient;
  plugin.sdf_staticdistance = static_distance;
  plugin.sdf_attribute = attribute;
  plugin.sdf_aabb = aabb;
  mjp_registerPlugin(&plugin);

  mjpDecoder decoder;
  mjp_defaultDecoder(&decoder);
  decoder.content_type = "model/pvdb";
  decoder.extension = ".pvdb";  // for a name without settings, to say what is missing
  decoder.can_decode = can_decode;
  decoder.decode = decode;
  mjp_registerDecoder(&decoder);
}
