// One 20 ms control interval, using the Python wheel's double precision MuJoCo.
#include <mujoco/mujoco.h>
#include <math.h>
#include <stdint.h>

typedef struct {
  mjModel *m;
  mjData *d;
  mjData *ref;
  const double *kp, *kd, *threshold;
  const int64_t *tracked, *feet;
  const float *x;
  const double *targets;
  double *pos, *ref_pos, *rot, *q, *centers;
  double friction;
  int n;
} Motion;

_Static_assert(sizeof(mjtNum) == sizeof(double), "MuJoCo must use doubles");

int check_abi(int version, int bytes) {
  return version == mjVERSION_HEADER && version == mj_version() && bytes == sizeof(Motion);
}

int advance(const Motion *e, int t, int delay) {
  mjModel *m = e->m;
  mjData *d = e->d;
  mjData *ref = e->ref;
  if (t < 0 || t >= e->n || delay < 0 || delay > 4 || m->nq != 36 ||
      m->nv != 35 || m->nu != 29) return -1;
  const double *target = e->targets + (size_t)t * 29;
  for (int i = 0; i < 29; ++i) {
    m->actuator_gainprm[i * mjNGAIN] = e->kp[i];
    m->actuator_biasprm[i * mjNBIAS + 1] = -e->kp[i];
    m->actuator_biasprm[i * mjNBIAS + 2] = -e->kd[i];
  }
  for (int i = 0; i < m->ngeom; ++i) m->geom_friction[3 * i] = e->friction;
  int sat = 0;
  for (int sub = 0; sub < 4; ++sub) {
    if (sub == delay) mju_copy(d->ctrl, target, 29);
    mj_step(m, d);
    for (int i = 0; i < 29; ++i) sat += fabs(d->actuator_force[i]) >= e->threshold[i];
  }
  mju_copy(d->ctrl, target, 29);
  for (int i = 0; i < mjNWARNING; ++i) if (d->warning[i].number) return -2;
  for (int i = 0; i < 36; ++i) if (!isfinite(d->qpos[i])) return -2;
  for (int i = 0; i < 8; ++i)
    mju_copy3(e->centers + ((size_t)t * 8 + i) * 3, d->geom_xpos + 3 * e->feet[i]);

  const float *row = e->x + ((size_t)t + 1) * 76;
  for (int i = 0; i < 3; ++i) ref->qpos[i] = row[i];
  double r[9];
  for (int i = 0; i < 9; ++i) r[i] = row[3+i];
  mju_mat2Quat(ref->qpos + 3, r);
  for (int i = 0; i < 29; ++i) ref->qpos[7+i] = row[18+i];
  mj_kinematics(m, d);
  mj_kinematics(m, ref);
  for (int i = 0; i < 14; ++i) {
    size_t offset = ((size_t)t * 14 + i) * 3;
    mju_copy3(e->pos + offset, d->xpos + 3 * e->tracked[i]);
    mju_copy3(e->ref_pos + offset, ref->xpos + 3 * e->tracked[i]);
  }
  mju_copy(e->rot + (size_t)t * 9, d->xmat + 9 * e->tracked[0], 9);
  mju_copy(e->q + (size_t)t * 29, d->qpos + 7, 29);
  return sat;
}
