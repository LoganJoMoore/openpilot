#ifndef SAFETY_MODES_HONDA_H
#define SAFETY_MODES_HONDA_H

#include "opendbc/safety/declarations.h"
#include "opendbc/safety/modes/honda_interceptor.h"
#include "opendbc/safety/modes/honda_stock_aol.h"

// All common address checks except SCM_BUTTONS which isn't on one Nidec safety configuration
#define HONDA_COMMON_NO_SCM_FEEDBACK_RX_CHECKS(pt_bus)                                                                                      \
  {.msg = {{0x1A6, (pt_bus), 8, 25U, .max_counter = 3U, .ignore_quality_flag = true},                  /* SCM_BUTTONS */       \
           {0x296, (pt_bus), 4, 25U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }}},                                 \
  {.msg = {{0x158, (pt_bus), 8, 100U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* ENGINE_DATA */      \
  {.msg = {{0x17C, (pt_bus), 8, 100U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* POWERTRAIN_DATA */  \

#define HONDA_COMMON_RX_CHECKS(pt_bus)                                                                                                  \
  HONDA_COMMON_NO_SCM_FEEDBACK_RX_CHECKS(pt_bus)                                                                                        \
  {.msg = {{0x326, (pt_bus), 8, 10U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* SCM_FEEDBACK */  \

// Alternate brake message is used on some Honda Bosch, and Honda Bosch radarless (where PT bus is 0)
#define HONDA_ALT_BRAKE_ADDR_CHECK(pt_bus)                                                                                              \
  {.msg = {{0x1BE, (pt_bus), 3, 50U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* BRAKE_MODULE */  \

enum {
  HONDA_BTN_NONE = 0,
  HONDA_BTN_MAIN = 1,
  HONDA_BTN_CANCEL = 2,
  HONDA_BTN_SET = 3,
  HONDA_BTN_RESUME = 4,
};

static int honda_brake = 0;
static bool honda_brake_switch_prev = false;
static bool honda_alt_brake_msg = false;
static bool honda_fwd_brake = false;
static bool honda_bosch_long = false;
static bool honda_bosch_odyssey_long = false;
static bool honda_bosch_radarless = false;
static bool honda_bosch_canfd = false;
static bool honda_accord_angle = false;
static bool honda_mvl_stock = false;
static uint8_t honda_mvl_buttons_fresh = 0U;
static bool honda_rdx_high_gas = false;
static bool aol_honda_bosch_long = false;
// Legacy and source-bound Honda owners are mutually exclusive. Both require
// the same physical MAIN timestamp, so retain a single storage location.
#define aol_honda_main_ts honda_stock_aol_main_ts
#define AOL_HONDA_MAIN_TIMEOUT_US 300000U
typedef enum {HONDA_NIDEC, HONDA_BOSCH} HondaHw;
static HondaHw honda_hw = HONDA_NIDEC;

static void aol_honda_reset(void) {
  aol_honda_bosch_long = false;
  aol_honda_main_ts = 0U;
}

static uint8_t aol_honda_request_mask(void) {
  return (heartbeat_engaged && !relay_malfunction && !safety_rx_checks_invalid &&
          (safety_get_ts_elapsed(microsecond_timer_get(), aol_host_request_ts) <= AOL_HOST_REQUEST_TIMEOUT_US)) ?
         aol_host_axis_mask : 0U;
}

static uint8_t aol_honda_permission_mask(void) {
  const bool main_current = acc_main_on &&
    (safety_get_ts_elapsed(microsecond_timer_get(), aol_honda_main_ts) <= AOL_HONDA_MAIN_TIMEOUT_US);
  uint8_t permission = 0U;
  if (main_current && aol_rx_healthy()) {
    const uint8_t request = aol_get_request_mask();
    permission = request & 0x1U;
    if (controls_allowed && ((request & 0x2U) != 0U)) {
      permission |= 0x2U;
    }
  }
  return permission;
}

static unsigned int honda_get_pt_bus(void) {
  return ((honda_hw == HONDA_BOSCH) && !honda_bosch_radarless && !honda_bosch_canfd) ? 1U : 0U;
}

static uint32_t honda_get_checksum(const CANPacket_t *msg) {
  int checksum_byte = GET_LEN(msg) - 1U;
  return (uint8_t)(msg->data[checksum_byte]) & 0xFU;
}

static uint32_t honda_compute_checksum(const CANPacket_t *msg) {
  int len = GET_LEN(msg);
  uint8_t checksum = 0U;
  unsigned int addr = msg->addr;
  while (addr > 0U) {
    checksum += (uint8_t)(addr & 0xFU); addr >>= 4;
  }
  for (int j = 0; j < len; j++) {
    uint8_t byte = msg->data[j];
    checksum += (uint8_t)(byte & 0xFU) + (byte >> 4U);
    if (j == (len - 1)) {
      checksum -= (byte & 0xFU);  // remove checksum in message
    }
  }
  return (uint8_t)((8U - checksum) & 0xFU);
}

static uint8_t honda_get_counter(const CANPacket_t *msg) {
  int counter_byte = GET_LEN(msg) - 1U;
  return (msg->data[counter_byte] >> 4U) & 0x3U;
}

// Nidec BRAKE_COMMAND (0x1FA) carries the brake in COMPUTER_BRAKE (bytes 0-1), except on Nidec hybrids
// (Clarity), whose brake module reads COMPUTER_BRAKE_HYBRID (bytes 6-7). Nothing else occupies those hybrid bits, so a
// non-hybrid leaves them 0 and the larger of the two is the brake the car will apply, with no hybrid safety param.
static int honda_nidec_brake(const CANPacket_t *msg) {
  int brake = (msg->data[0] << 2) + ((msg->data[1] >> 6) & 0x3U);
  int brake_hybrid = (msg->data[6] << 2) + ((msg->data[7] >> 6) & 0x3U);
  return SAFETY_MAX(brake, brake_hybrid);
}

// Angle-mode EPS (safety param HONDA_PARAM_ANGLE with an angle profile), protocol v3 (car/honda/meps/protocol.py, builds
// 0x15 and 0x16). The modified EPS firmware reads 0xE4 bytes 0-1 as a steering-wheel angle target in its rack-linear angle
// (0.1 deg, the 0x14A sign), when byte 2 bits 3:2 = 3 with the request bit 0 (byte 2 = 0x4C DRIVE; YIELD 0x0C is not
// allowed, the EPS owns the override law; byte 3 zero). A target of 0 steers to centre, so the torque rule "bytes 0-1 must
// be 0" does not protect an angle car. Earlier protocols (request + payload bit) are not allowed.
// Rules: the standard vehicle-model angle rule of the other angle brands (steer_angle_cmd_checks_vm: 3.6 m/s^2 lateral
// accel, 3.6 m/s^3 lateral jerk, at speed - 1 m/s, last target reset to the measured angle after a violation or while
// not steering), plus Honda's frame format:
//  - lateral not allowed, or not an angle frame: bytes 0-1, the request and the payload bit must be 0 and the marker
//    only as STANDBY (0x0D with a zero target); byte 3 always 0
//  - steering needs a measured angle (the profile's RX check, below) no older than 50 ms
//  - |target| <= the 3.6 m/s^2 angle of the profile's row, capped at 578.4 deg. No exemptions.
//  - per-frame step <= the angle the jerk limit allows in 10 ms: with jerk = accel = 3.6, that is the 3.6 m/s^2 angle
//    per second (31.8 deg/s at 20 m/s), and never more than the EPS's own jump threshold
//  - the first target after not steering or after a blocked frame is within one step of the measured angle (any of
//    the last 6 measured samples when that target is checked)
// Evidence: rwd-xray lab/clarity/PANDA_ANGLE_SAFETY_20261121 (re-simulated sender on the owner's drives, closed loop).
// Angle profiles: a 4-bit index, bits 2:0 in param bits 15:13 and bit 3 in param bit 8 (256), read only with the angle bit
// set: 256 is otherwise the Nidec Odyssey TWN word, which has no angle EPS. Profile 1..15 is one platform's row in
// HONDA_ANGLE_VM_PARAMS, on Nidec or Bosch: 0x6A2 EPS_LINEAR_ANGLE on the powertrain bus (the rack-linear angle, raw angle
// minus reference, before the firmware VGR map) is the RX check and the only measured angle (0x14A and 0x156 never feed
// it). The linear unit is steering-wheel degrees at the on-center ratio, so the 3.6 m/s^2 angle is the standard vehicle
// model at that ratio (each EPS's own clamp is never tighter). A profile without a row never steers. Profile 0: on Bosch
// the Accord angle-loop EPS firmware (honda_angle_setpoint_capable, its own rule), on Nidec nothing (never steers).
// Gateway profile (HONDA_ANGLE_PROFILE_TVA, the 2018-22 Accord): the car's CAN gateway forwards only the EPS's stock 0x14A,
// 0x18F and 0x1AB, so 0x6A2 never arrives. 0x14A is the RX check and the measured angle is the firmware's own map inverted
// (honda_tva_linear_of; the same integer procedure as opendbc car/honda/meps/tva_angle.py), taken only while the three
// STEER_SENSOR_STATUS bits (byte 4 bits 2:0) read 1 and the angle is not the invalid 0x7FFF; any other 0x14A refreshes
// nothing, so the measured angle goes stale (> 50 ms) and steering is blocked. 0x6A2 never feeds this profile.
#define HONDA_PARAM_ANGLE 4096U
#define HONDA_ANGLE_MEAS_TIMEOUT_US 50000U
#define HONDA_ANGLE_MAX_LINEAR 5784  // 0.1 deg: the 500 deg published cap in linear units
#define HONDA_PARAM_ANGLE_PROFILE_SHIFT 13U
#define HONDA_PARAM_ANGLE_PROFILE_MASK 0xE000U  // bits 15:13: profile bits 2:0
#define HONDA_PARAM_ANGLE_PROFILE_HI 256U       // bit 8: profile bit 3, only with HONDA_PARAM_ANGLE
static uint16_t honda_angle_profile = 0U;   // 1..15: a vehicle-model row
#define HONDA_ANGLE_PROFILE_NONE 16U  // angle mode without a profile: no row, never steers
// RDX (TJB carry build): the RDX gateway drops 0x6A2, so the EPS carries the low byte of the same LINEAR_ANGLE word in 9 bits
// of every 0x18F STEER_STATUS (byte 6 bit 7 marker; P = byte 6 bit 6, byte 5 bits 7:4, byte 4 bits 2:0, MSB first), only in
// angle mode with its reference latched. The high bits come from 0x156 STEERING_SENSORS through the rack's measured ratio
// map G (rwd-xray RDX_A_ROUTE2_20261204/vgr: |linear - G(0x156)| <= 7.5 deg on 434,466 car frames; a low byte is unique
// within 12.8 deg): theta = the value with low byte P nearest to G(0x156). In this profile 0x18F on the powertrain bus is
// the RX check and its resolved samples (100 Hz) are the only measured angle (0x6A2 and 0x14A never feed it); a carry frame
// needs a 0x156 (an RX check in this profile) no older than 20 ms, and a theta more than 12.8 deg from the previous frame's is no sample.
// Stock firmware in standby never sets the marker, so a non-carry image never gets a measured angle and never steers.
// Same integer procedure as opendbc car/honda/meps/carry_18f.py.
#define HONDA_ANGLE_PROFILE_CARRY 10U
#define HONDA_ANGLE_CARRY_S156_AGE_US 20000U
#define HONDA_ANGLE_CARRY_JUMP_MAX 128

// the angle profile in an angle-mode param (bits 15:13 low, bit 8 high)
static uint16_t honda_angle_profile_of(uint16_t param_raw) {
  uint16_t profile = (param_raw & HONDA_PARAM_ANGLE_PROFILE_MASK) >> HONDA_PARAM_ANGLE_PROFILE_SHIFT;
  if (GET_FLAG(param_raw, HONDA_PARAM_ANGLE_PROFILE_HI)) {
    profile |= 8U;
  }
  return profile;
}

// the param without the angle bits, for the exact-value checks of every other option. Bit 8 is an angle bit only with the
// angle bit set (otherwise the Odyssey TWN's 260 / 804 words keep it).
static uint16_t honda_param_without_angle(uint16_t param_raw) {
  uint16_t mask = HONDA_PARAM_ANGLE | HONDA_PARAM_ANGLE_PROFILE_MASK;
  if (GET_FLAG(param_raw, HONDA_PARAM_ANGLE)) {
    mask |= HONDA_PARAM_ANGLE_PROFILE_HI;
  }
  return param_raw & (uint16_t)~mask;
}
static bool honda_angle_mode = false;
static int honda_angle_last = 0;
static bool honda_angle_from_wheel = true;   // the next target's step is measured from the wheel, not the last target
static bool honda_angle_meas_seen = false;
static uint32_t honda_angle_meas_ts = 0U;
static bool honda_angle_carry_s156_seen = false;  // carry profile: a checksum-valid 0x156 seen
static int honda_angle_carry_s156 = 0;            // its STEER_ANGLE raw (0.1 deg)
static uint32_t honda_angle_carry_s156_ts = 0U;
static bool honda_angle_carry_prev_ok = false;    // the previous 0x18F gave a sample
static int honda_angle_carry_prev = 0;
// the EPS reports its hard-press latch (0x18F STEER_STATUS 4, NO_TORQUE_ALERT_2): no steering frame while it holds. The
// AOL policies withdraw lateral at status 2 but treat 4 as a normal state (it is one on a torque car); an angle target
// re-armed inside the latch lands on a wheel the driver is forcing (rwd-xray RDX_A_ROUTE2_20261204/route13).
static bool honda_angle_eps_latch = false;

static void honda_angle_reset(bool enabled) {
  honda_angle_mode = enabled;
  honda_angle_last = 0;
  honda_angle_from_wheel = true;
  honda_angle_meas_seen = false;
  honda_angle_meas_ts = 0U;
  honda_angle_carry_s156_seen = false;
  honda_angle_carry_s156 = 0;
  honda_angle_carry_s156_ts = 0U;
  honda_angle_carry_prev_ok = false;
  honda_angle_carry_prev = 0;
  honda_angle_eps_latch = false;
}

// x >= xs[0]: the only table (the jump threshold) starts at 0 m/s and its speed is clamped to at least 1 m/s
static float honda_angle_interp(const float *xs, const float *ys, int n, float x) {
  float ret = ys[n - 1];
  for (int i = 0; i < (n - 1); i++) {
    if (x < xs[i + 1]) {
      ret = ys[i] + ((ys[i + 1] - ys[i]) * (x - xs[i]) / (xs[i + 1] - xs[i]));
      break;
    }
  }
  return ret;
}

// the angle profiles' vehicle models (index = profile - 1), the same rows as opendbc car/honda/angle_profiles.py
static const AngleSteeringParams HONDA_ANGLE_VM_PARAMS[] = {
  // measured on-center SR and understeer per platform, cautious side (angle_profiles.py); a platform shares a row only
  // when its limit stays within 0.90-1.00 of its own model (test_angle_profiles.py)
  {.slip_factor = -0.000782, .steer_ratio = 16.28, .wheelbase = 2.66},  // 1: HONDA_CRV_5G; HONDA_INSIGHT
  {.slip_factor = -0.000448, .steer_ratio = 14.99, .wheelbase = 2.70},  // 2: HONDA_CIVIC (Nidec)
  {.slip_factor = -0.000638, .steer_ratio = 16.0, .wheelbase = 2.70},   // 3: HONDA_CIVIC_BOSCH
  {.slip_factor = -0.00035, .steer_ratio = 17.81, .wheelbase = 3.00},   // 4: HONDA_ODYSSEY
  {.slip_factor = -0.00075, .steer_ratio = 18.01, .wheelbase = 3.18},   // 5: HONDA_RIDGELINE
  {.slip_factor = -0.001329, .steer_ratio = 17.47, .wheelbase = 2.82},  // 6: HONDA_PILOT
  {.slip_factor = -0.000973, .steer_ratio = 17.0, .wheelbase = 2.53},   // 7: HONDA_FIT
  {.slip_factor = -0.0008, .steer_ratio = 16.40, .wheelbase = 2.83},    // 8: HONDA_ACCORD (TVA angle build 0x15)
  {.slip_factor = -0.0006125, .steer_ratio = 15.435, .wheelbase = 2.78},  // 9: HONDA_ACCORD_9G (T2F EPS, declared: no CAN diagnostics)
  {.slip_factor = -0.00077, .steer_ratio = 16.79, .wheelbase = 2.75},    // 10: ACURA_RDX_3G (TJB carry build: angle from 0x18F)
  {.slip_factor = -0.00049, .steer_ratio = 17.38, .wheelbase = 2.75},    // 11: HONDA_CLARITY
};
#define HONDA_ANGLE_VM_PROFILES (sizeof(HONDA_ANGLE_VM_PARAMS) / sizeof(HONDA_ANGLE_VM_PARAMS[0]))

// a vehicle-model profile with a row
static bool honda_angle_vm_valid(void) {
  return (honda_angle_profile >= 1U) && (honda_angle_profile <= HONDA_ANGLE_VM_PROFILES);
}

// a vehicle-model profile: the 3.6 m/s^2 angle, 0.1 deg (speed m/s, >= 1); 0 without a row
static float honda_angle_accel_limit_vm(float speed) {
  float lim = 0.0f;
  if (honda_angle_vm_valid()) {
    const AngleSteeringParams params = HONDA_ANGLE_VM_PARAMS[honda_angle_profile - 1U];
    const float max_accel = ISO_LATERAL_ACCEL + (EARTH_G * AVERAGE_ROAD_ROLL);  // ~3.6 m/s^2
    const float curvature_factor = get_curvature_factor(speed, params);
    lim = get_angle_from_curvature(max_accel / (speed * speed), curvature_factor, params) * 10.0f;
  }
  return SAFETY_MIN(lim, (float)HONDA_ANGLE_MAX_LINEAR);
}

#define HONDA_ANGLE_PROFILE_TVA 8U   // the Accord: EPS behind the gateway, measured angle from 0x14A

// floor division (b > 0) of signed ints: the firmware's arithmetic right shifts (a >> n == floor(a / 2^n)) and opendbc's
// Python // and >>, without shifting a signed value
static int honda_tva_fdiv(int a, int b) {
  int q = a / b;
  if (((a % b) != 0) && (a < 0)) {
    q -= 1;
  }
  return q;
}

// TVA A160 0x14A STEER_ANGLE for motor counts d from the EEPROM neutral (FUN_3BD7C / FUN_3E6D8 / FUN_3E600; cal 0xC6xxx)
static int honda_tva_wire_of(int d) {
  static const int X[8] = {0, 784, 1162, 1503, 1858, 2284, 4340, 11513};
  static const int Y[8] = {0, 43, 59, 69, 73, 72, 45, -52};
  const int ad = (d < 0) ? -d : d;
  const int x = (ad * 45) / 512;   // ad >= 0: the firmware's >> 9
  int y = Y[7];
  if (x < X[7]) {
    int i = 1;
    while ((i < 7) && (x > X[i])) {
      i++;
    }
    y = (((Y[i] - Y[i - 1]) * (x - X[i - 1])) / (X[i] - X[i - 1])) + Y[i - 1];  // C truncation, as the firmware
  }
  if (d < 0) {
    y = -y;
  }
  const int lin = honda_tva_fdiv(honda_tva_fdiv(honda_tva_fdiv(d, 8) * 1159, 256) * 900, 16384);
  return y + lin;   // -(s * F + s * lin) with s = -1
}

// 0x6A2 LINEAR_ANGLE for motor counts d
static int honda_tva_theta_of(int d) {
  return honda_tva_fdiv(d * 571, 16384);
}

#define HONDA_TVA_D_MAX 160000

// binary search over motor counts: the first d with wire_of(d) >= wire, or (upper) the last d with wire_of(d) <= wire
static int honda_tva_search(int wire, bool upper) {
  int lo = -HONDA_TVA_D_MAX;
  int hi = HONDA_TVA_D_MAX;
  for (int k = 0; (k < 24) && (lo < hi); k++) {
    if (upper) {
      const int mid = honda_tva_fdiv(lo + hi + 1, 2);
      if (honda_tva_wire_of(mid) <= wire) {
        lo = mid;
      } else {
        hi = mid - 1;
      }
    } else {
      const int mid = honda_tva_fdiv(lo + hi, 2);
      if (honda_tva_wire_of(mid) >= wire) {
        hi = mid;
      } else {
        lo = mid + 1;
      }
    }
  }
  return lo;
}

// 0x14A STEER_ANGLE -> the 0x6A2-equivalent linear angle: of the motor counts the search gives for it, the 0x6A2 value that
// covers the most (a tie goes to the smaller magnitude)
static int honda_tva_linear_of(int wire) {
  const int d_lo = honda_tva_search(wire, false);
  const int d_hi = SAFETY_MAX(honda_tva_search(wire, true), d_lo);
  int best_t = 0;
  int best_n = -1;
  int t = honda_tva_theta_of(d_lo);
  for (int k = 0; k < 16; k++) {
    const int s = SAFETY_MAX(d_lo, -honda_tva_fdiv(-(t * 16384), 571));
    const int e = SAFETY_MIN(d_hi, -honda_tva_fdiv(-((t + 1) * 16384), 571) - 1);
    const int n = e - s + 1;
    const int at = (t < 0) ? -t : t;
    const int ab = (best_t < 0) ? -best_t : best_t;
    if ((n > best_n) || ((n == best_n) && (at < ab))) {
      best_t = t;
      best_n = n;
    }
    if (e >= d_hi) {
      break;
    }
    t++;
  }
  return best_t;
}

// a 0x14A frame of the gateway profile (RX check: checksum, counter and rate already verified)
static void honda_angle_tva_sample(const CANPacket_t *msg) {
  const int wire = to_signed((msg->data[0] << 8) | msg->data[1], 16);
  if (((msg->data[4] & 7U) == 7U) && (wire != 0x7FFF)) {
    update_sample(&angle_meas, honda_tva_linear_of(wire));
    honda_angle_meas_seen = true;
    honda_angle_meas_ts = microsecond_timer_get();
  }
}

// a rack-linear sample (0x6A2 bytes 0-1, or the carry): the first one fills the whole window
static void honda_angle_linear_sample_value(int lin) {
  if (!honda_angle_meas_seen) {
    for (int i = 0; i < 6; i++) {
      update_sample(&angle_meas, lin);
    }
  } else {
    update_sample(&angle_meas, lin);
  }
  honda_angle_meas_seen = true;
  honda_angle_meas_ts = microsecond_timer_get();
}

static void honda_angle_linear_sample(const CANPacket_t *msg) {
  honda_angle_linear_sample_value(to_signed((msg->data[0] << 8) | msg->data[1], 16));
}

// the RDX rack's ratio map: |0x156| raw (0.1 deg) -> |linear| raw (0.1 deg), odd-symmetric, the last segment extends
static int honda_angle_carry_g(int raw156) {
  static const int BP[42] = {0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800,
                             1900, 2000, 2100, 2200, 2300, 2400, 2500, 2600, 2700, 2800, 2900, 3000, 3100, 3200, 3300, 3400, 3500,
                             3600, 3700, 3800, 3900, 4080, 4100};
  static const int LIN[42] = {0, 99, 196, 293, 392, 493, 596, 704, 816, 933, 1052, 1173, 1294, 1415, 1534, 1651, 1767, 1881, 1995,
                              2109, 2223, 2339, 2456, 2574, 2693, 2814, 2936, 3059, 3181, 3302, 3423, 3543, 3661, 3778, 3894, 4008,
                              4123, 4238, 4353, 4470, 4687, 4712};
  const int a = (raw156 < 0) ? -raw156 : raw156;
  int i = 1;
  while ((i < 41) && (a > BP[i])) {
    i++;
  }
  const int g = LIN[i - 1] + (((LIN[i] - LIN[i - 1]) * (a - BP[i - 1])) / (BP[i] - BP[i - 1]));
  return (raw156 < 0) ? -g : g;
}

// the theta with low byte p nearest to G(0x156)
static int honda_angle_carry_resolve(int p, int raw156) {
  const int g = honda_angle_carry_g(raw156);
  const int g_lo = ((g % 256) + 256) % 256;   // the two's-complement low byte of g, in 0..255
  return g + (((p - g_lo) + 384) % 256) - 128;
}

// carry profile: one 0x18F (an RX check: checksum, counter and rate already verified)
static void honda_angle_carry_sample(const CANPacket_t *msg) {
  const bool marker = GET_BIT(msg, 55U);
  const bool s156_fresh = honda_angle_carry_s156_seen &&
                          ((microsecond_timer_get() - honda_angle_carry_s156_ts) <= HONDA_ANGLE_CARRY_S156_AGE_US);
  if (marker && s156_fresh) {
    const uint32_t p = ((((uint32_t)msg->data[6] >> 6U) & 1U) << 7U) | (((uint32_t)msg->data[5] >> 4U) << 3U) |
                       ((uint32_t)msg->data[4] & 7U);   // P7 byte6 b6, P6..3 byte5 b7..4, P2..0 byte4 b2..0
    const int theta = honda_angle_carry_resolve((int)p, honda_angle_carry_s156);
    const int jump = theta - honda_angle_carry_prev;
    if (honda_angle_carry_prev_ok && ((jump > HONDA_ANGLE_CARRY_JUMP_MAX) || (jump < -HONDA_ANGLE_CARRY_JUMP_MAX))) {
      honda_angle_carry_prev_ok = false;   // a resolution slip: no sample, re-resolve from 0x156 next frame
    } else {
      honda_angle_carry_prev = theta;
      honda_angle_carry_prev_ok = true;
      honda_angle_linear_sample_value(theta);
    }
  } else {
    honda_angle_carry_prev_ok = false;
  }
}

// 0x18F STEER_STATUS on the powertrain bus -> the hard-press latch. 0x18F is an RX check only with the stock AOL EPS check
// or the carry profile, so it arrives through the RX hook there and through the optional ingress hook otherwise; the
// checksum is verified here for both. Status: byte 4 high nibble in the 7-byte frame, low nibble in the 6-byte frame
// (as honda_stock_aol reads it).
static void honda_angle_eps_status(const CANPacket_t *msg) {
  if ((msg->addr == 0x18FU) && ((GET_LEN(msg) == 7U) || (GET_LEN(msg) == 6U)) &&
      (honda_compute_checksum(msg) == honda_get_checksum(msg))) {
    const uint8_t status = (GET_LEN(msg) == 7U) ? ((msg->data[4] >> 4U) & 0xFU) : (msg->data[4] & 0xFU);
    honda_angle_eps_latch = status == 4U;
  }
}

static void honda_angle_rx(const CANPacket_t *msg, unsigned int pt_bus) {
  if (honda_angle_mode && (msg->bus == pt_bus)) {
    if (msg->addr == 0x158U) {
      UPDATE_VEHICLE_SPEED(((msg->data[0] << 8) | msg->data[1]) * 0.01 / 3.6);  // XMISSION_SPEED, 0.01 kph
    }
    honda_angle_eps_status(msg);
    if ((msg->addr == 0x156U) && (honda_angle_profile == HONDA_ANGLE_PROFILE_CARRY)) {  // the carry's high bits: an RX check here
      honda_angle_carry_s156 = to_signed((msg->data[0] << 8) | msg->data[1], 16);
      honda_angle_carry_s156_ts = microsecond_timer_get();
      honda_angle_carry_s156_seen = true;
    }
    if ((msg->addr == 0x18FU) && (honda_angle_profile == HONDA_ANGLE_PROFILE_CARRY)) {
      honda_angle_carry_sample(msg);
    }
    if ((msg->addr == 0x6A2U) && (honda_angle_profile != HONDA_ANGLE_PROFILE_TVA) &&
        (honda_angle_profile != HONDA_ANGLE_PROFILE_CARRY)) {  // the RX check of a profile: checksum and counter already verified
      honda_angle_linear_sample(msg);
    }
    if ((msg->addr == 0x14AU) && (honda_angle_profile == HONDA_ANGLE_PROFILE_TVA)) {  // the gateway profile's RX check
      honda_angle_tva_sample(msg);
    }
  }
}

// Nidec: every angle source is an RX check, so the optional ingress hook only carries 0x18F STEER_STATUS (the hard-press
// latch) on the cars where 0x18F is not one, and never feeds a measured angle.
static void honda_angle_optional_rx(const CANPacket_t *msg) {
  if (honda_angle_mode && (msg->bus == honda_get_pt_bus())) {
    honda_angle_eps_status(msg);
  }
}

// real-time rate limit: the standard angle brands' window (lateral.h rt_angle_rate_limit_check): at most
// 100 Hz * 250 ms * 1.2 + 1 = 31 steering frames per 250 ms, so the target moves at most 31 x the per-frame step
// (jerk/EPS jump) per window. openpilot sends 100 Hz: 25 per window.
static bool honda_angle_tx_violation(const CANPacket_t *msg) {
  static const AngleSteeringLimits RT_LIMITS = {
    .frequency = 100U,
  };
  static const float V[9] = {0., 5., 8., 10., 12., 15., 20., 25., 30.};
  static const float JUMP[9] = {40., 40., 31., 25., 19., 10., 10., 10., 10.};          // EPS jump threshold, 0.1 deg per frame
  const int target = to_signed((msg->data[0] << 8) | msg->data[1], 16);
  const bool request = GET_BIT(msg, 23U);
  const bool payload = GET_BIT(msg, 21U);
  // byte 2 = 0x4C is DRIVE, the only steering frame (build 0x15 never yields: the EPS owns the override law, so a YIELD
  // frame 0x0C is blocked); 0x0D with a zero target is STANDBY; any other byte 2 with bits 3:2 = 3 is a blocked marker
  const uint8_t b2 = msg->data[2];
  const bool marker = (b2 & 0x0CU) == 0x0CU;
  const bool steering = b2 == 0x4CU;
  const bool standby = (b2 == 0x0DU) && (target == 0);
  bool violation = msg->data[3] != 0U;

  if (!lateral_controls_allowed() || !steering) {
    violation |= (target != 0) || request || payload;
    violation |= marker && !standby;   // the marker only as STANDBY when not steering
    // not steering: the real-time window starts over (as the torque check resets its window)
    rt_angle_msgs = 0U;
    ts_angle_check_last = microsecond_timer_get();
  } else {
    // fudge the speed down 1 m/s: both limits only widen as speed falls
    const float speed = SAFETY_MAX(((float)vehicle_speed.min / VEHICLE_SPEED_FACTOR) - 1.0f, 1.0f);
    const bool meas_fresh = honda_angle_meas_seen &&
      (safety_get_ts_elapsed(microsecond_timer_get(), honda_angle_meas_ts) <= HONDA_ANGLE_MEAS_TIMEOUT_US);
    const float lim = honda_angle_accel_limit_vm(speed);
    const int angle_max = HONDA_ANGLE_MAX_LINEAR;
    // jerk limit: with lateral jerk = lateral accel = 3.6, the angle rate is the accel angle per second (100 Hz frames)
    const float step = SAFETY_MIN(lim / 100.0f, honda_angle_interp(V, JUMP, 9, speed));
    const int step_can = (int)(step + 1.0f);
    const int lim_can = (int)(lim + 1.0f);
    // from the wheel: within one step of the last 6 measured samples (the standard's inactive check uses the same
    // min/max window; openpilot's carState angle is 10-20 ms older than the newest 0x14A); otherwise of the last target
    const int hi = honda_angle_from_wheel ? SAFETY_CLAMP(angle_meas.max, -angle_max, angle_max) : honda_angle_last;
    const int lo = honda_angle_from_wheel ? SAFETY_CLAMP(angle_meas.min, -angle_max, angle_max) : honda_angle_last;
    violation |= !meas_fresh;
    violation |= honda_angle_eps_latch;   // the EPS hard-press latch: no steering frame until it clears
    violation |= !honda_angle_vm_valid();
    violation |= safety_max_limit_check(target, hi + step_can, lo - step_can);
    violation |= safety_max_limit_check(target, lim_can, -lim_can);
    violation |= rt_angle_rate_limit_check(RT_LIMITS);   // always evaluated: it counts the frame
  }
  honda_angle_last = target;
  // not steering, or a violation: the next target must be within one step of the wheel, measured when it is checked
  // (the standard resets the last target to the measured angle here; checking against the samples current at the next
  // frame follows a wheel that moves in between)
  honda_angle_from_wheel = violation || !lateral_controls_allowed() || !steering;
  return violation;
}

// The Accord angle-loop EPS firmware (39990-TVA,A16x) exists only on classic Bosch. On it a 0xE4 frame with
// STEER_CONTROL_ARM == 2 carries an angle setpoint in bytes 0-1 (-0.1 deg); the EPS runs its angle lane on no other
// frame, and the stock camera only ever sends 0 or 1 there. Selected by HONDA_PARAM_ANGLE with no angle profile on a
// classic Bosch base config (honda_bosch_init); never with honda_angle_mode.
static bool honda_angle_setpoint_capable(void) {
  return (honda_hw == HONDA_BOSCH) && honda_accord_angle;
}

static void honda_rx_hook(const CANPacket_t *msg) {
  const bool pcm_cruise = ((honda_hw == HONDA_BOSCH) && !honda_bosch_long) || ((honda_hw == HONDA_NIDEC) && !honda_interceptor);
  unsigned int pt_bus = honda_get_pt_bus();
  bool normal_engagement = false;

  // sample speed
  if (msg->addr == 0x158U) {
    vehicle_moving = msg->data[0] | msg->data[1];
  }
  honda_angle_rx(msg, pt_bus);

  // speed for the angle setpoint check (Accord angle-loop EPS)
  if (honda_angle_setpoint_capable()) {
    if (msg_matches(msg, 0x158U, pt_bus)) {
      // ENGINE_DATA XMISSION_SPEED, 0.01 kph
      UPDATE_VEHICLE_SPEED(((msg->data[0] << 8) | msg->data[1]) * 0.01 * KPH_TO_MS);
    }
  }

  // check ACC main state
  // 0x326 for all Bosch and some Nidec, 0x1A6 for some Nidec
  if ((!aol_honda_bosch_long && ((msg->addr == 0x326U) || (msg->addr == 0x1A6U))) ||
      (aol_honda_bosch_long && msg_matches(msg, 0x326U, pt_bus, 8U))) {
    acc_main_on = GET_BIT(msg, ((msg->addr == 0x326U) ? 28U : 47U));
    if (aol_honda_bosch_long && (msg->addr == 0x326U)) {
      aol_honda_main_ts = microsecond_timer_get();
    }
    if (!acc_main_on) {
      controls_allowed = false;
      aol_set_host_request(0U);
    }
  }

  // enter controls when PCM enters cruise state
  if (pcm_cruise && (msg->addr == 0x17CU)) {
    const bool cruise_engaged = GET_BIT(msg, 38U);
    // engage on rising edge
    if (cruise_engaged && !cruise_engaged_prev) {
      normal_engagement = !controls_allowed;
      enter_controls();
    }

    // Since some Nidec cars can brake down to 0 after the PCM disengages,
    // we don't disengage when the PCM does.
    if (!cruise_engaged && (honda_hw != HONDA_NIDEC)) {
      controls_allowed = false;
    }
    cruise_engaged_prev = cruise_engaged;
  }

  // state machine to enter and exit controls for button enabling
  // 0x1A6 for the ILX, 0x296 for the Civic Touring
  if ((!aol_honda_bosch_long && (msg_matches(msg, 0x1A6U, pt_bus) || msg_matches(msg, 0x296U, pt_bus))) ||
      (aol_honda_bosch_long && msg_matches(msg, 0x296U, pt_bus, 4U))) {
    if (honda_mvl_stock && msg_matches(msg, 0x296U, pt_bus, 4U) && (honda_mvl_buttons_fresh > 0U)) {
      honda_mvl_buttons_fresh--;
    }
    int button = (msg->data[0] & 0xE0U) >> 5;

    // enter controls on the falling edge of set or resume
    bool set = (button != HONDA_BTN_SET) && (cruise_button_prev == HONDA_BTN_SET);
    bool res = (button != HONDA_BTN_RESUME) && (cruise_button_prev == HONDA_BTN_RESUME);
    if (acc_main_on && !pcm_cruise && (set || res)) {
      normal_engagement = !controls_allowed;
      enter_controls();
    }

    // exit controls once main or cancel are pressed. With stock AOL, CANCEL ends only longitudinal, like the brake:
    // the host's lateral request stands and the AOL token keeps lateral permission. MAIN still withdraws both.
    if ((button == HONDA_BTN_MAIN) || (button == HONDA_BTN_CANCEL)) {
      controls_allowed = false;
      if ((button == HONDA_BTN_CANCEL) && honda_stock_aol_flag(HONDA_STOCK_ENABLED)) {
        // Retain only the existing lateral request without renewing its deadline.
        aol_host_axis_mask &= 1U;
      } else {
        aol_set_host_request(0U);
      }
    }
    cruise_button_prev = button;
  }

  // user brake signal on 0x17C reports applied brake from computer brake on accord
  // and crv, which prevents the usual brake safety from working correctly. these
  // cars have a signal on 0x1BE which only detects user's brake being applied so
  // in these cases, this is used instead.
  // most hondas: 0x17C
  // accord, crv: 0x1BE
  if (honda_alt_brake_msg) {
    if (msg->addr == 0x1BEU) {
      brake_pressed = GET_BIT(msg, 4U);
    }
  } else {
    if (msg->addr == 0x17CU) {
      // also if brake switch is 1 for two CAN frames, as brake pressed is delayed
      const bool brake_switch = GET_BIT(msg, 32U);
      brake_pressed = (GET_BIT(msg, 53U)) || (brake_switch && honda_brake_switch_prev);
      honda_brake_switch_prev = brake_switch;
    }
  }

  honda_interceptor_rx(msg);
  if (!honda_interceptor && (msg->addr == 0x17CU)) {
    gas_pressed = msg->data[0] != 0U;
  }

  // disable stock Honda AEB in alternative experience
  if (!(alternative_experience & ALT_EXP_DISABLE_STOCK_AEB)) {
    if (msg_matches(msg, 0x1FAU, 2U)) {
      bool honda_stock_aeb = GET_BIT(msg, 29U);
      int honda_stock_brake = honda_nidec_brake(msg);

      // Forward AEB when stock braking is higher than openpilot braking
      // only stop forwarding when AEB event is over
      if (!honda_stock_aeb) {
        honda_fwd_brake = false;
      } else if (honda_stock_brake >= honda_brake) {
        honda_fwd_brake = true;
      } else {
        // Leave Honda forward brake as is
      }
    }
  }
  honda_stock_aol_rx(msg, pt_bus, normal_engagement);
}

static bool honda_tx_hook(const CANPacket_t *msg) {
  const LongitudinalLimits HONDA_BOSCH_LONG_LIMITS = {
    .max_accel = 350,   // accel is used for brakes
    .min_accel = -350,

    .max_gas = honda_rdx_high_gas ? 2200 : 2000,
    .inactive_gas = -30000,
  };

  const LongitudinalLimits HONDA_NIDEC_LONG_LIMITS = {
    .max_gas = 198,  // 0xc6
    .max_brake = 255,

    .inactive_speed = 0,
  };

  bool tx = true;

  unsigned int bus_pt = honda_get_pt_bus();
  unsigned int bus_buttons = (honda_bosch_radarless) ? 2U : bus_pt;  // the camera controls ACC on radarless Bosch cars

  // ACC_HUD: safety check (nidec w/o pedal)
  if (msg_matches(msg, 0x30CU, bus_pt)) {
    int pcm_speed = (msg->data[0] << 8) | msg->data[1];
    int pcm_gas = msg->data[2];

    bool violation = false;
    violation |= longitudinal_speed_checks(pcm_speed, HONDA_NIDEC_LONG_LIMITS);
    violation |= longitudinal_gas_checks(pcm_gas, HONDA_NIDEC_LONG_LIMITS);
    if (violation) {
      tx = false;
    }
  }

  // BRAKE: safety check (nidec)
  if (msg_matches(msg, 0x1FAU, bus_pt)) {
    honda_brake = honda_nidec_brake(msg);
    // COMPUTER_BRAKE keeps the Nidec 255. COMPUTER_BRAKE_HYBRID, read only by a hybrid's brake module (Clarity), may
    // reach 320: the stock ACC camera's own ceiling on that field (00000042--6d427003af segs 5/10), where 255 left
    // openpilot's hardest braking at ~-2.7 m/s2 against a -3.5 plan.
    const LongitudinalLimits HONDA_NIDEC_HYBRID_LIMITS = {.max_brake = 320};
    int brake_standard = (msg->data[0] << 2) + ((msg->data[1] >> 6) & 0x3U);
    int brake_hybrid = (msg->data[6] << 2) + ((msg->data[7] >> 6) & 0x3U);
    if (longitudinal_brake_checks(brake_standard, HONDA_NIDEC_LONG_LIMITS) ||
        longitudinal_brake_checks(brake_hybrid, HONDA_NIDEC_HYBRID_LIMITS)) {
      tx = false;
    }
    if (honda_fwd_brake) {
      tx = false;
    }

    // AEB: block all actuation. stock AEB messages are forwarded from the camera instead
    bool aeb_req = GET_BIT(msg, 29U);  // AEB_REQ_1
    int aeb_req_2 = msg->data[3] & 0x7U;  // AEB_REQ_2
    int aeb_status = msg->data[5] & 0x3U;  // AEB_STATUS
    if (aeb_req || (aeb_req_2 != 0) || (aeb_status != 0)) {
      tx = false;
    }
  }

  // BRAKE/GAS: safety check (bosch)
  if (msg_matches(msg, 0x1DFU, bus_pt)) {
    int accel = (msg->data[3] << 3) | ((msg->data[4] >> 5) & 0x7U);
    accel = to_signed(accel, 11);

    int gas = (msg->data[0] << 8) | msg->data[1];
    gas = to_signed(gas, 16);

    bool violation = false;
    const LongitudinalLimits gas_limits = {
      .min_gas = honda_bosch_odyssey_long ? -60 : HONDA_BOSCH_LONG_LIMITS.min_gas,
      .max_gas = HONDA_BOSCH_LONG_LIMITS.max_gas,
      .inactive_gas = HONDA_BOSCH_LONG_LIMITS.inactive_gas,
    };
    violation |= longitudinal_accel_checks(accel, HONDA_BOSCH_LONG_LIMITS);
    violation |= longitudinal_gas_checks(gas, gas_limits);

    // AEB: block all actuation
    violation |= GET_BIT(msg, 33U);  // AEB_STATUS
    violation |= GET_BIT(msg, 43U);  // AEB_PREPARE
    violation |= GET_BIT(msg, 47U);  // AEB_BRAKING
    if (violation) {
      tx = false;
    }
  }

  // ACCEL: safety check (radarless)
  if (msg_matches(msg, 0x1C8U, bus_pt)) {
    int accel = (msg->data[0] << 4) | (msg->data[1] >> 4);
    accel = to_signed(accel, 12);

    bool violation = false;
    violation |= longitudinal_accel_checks(accel, HONDA_BOSCH_LONG_LIMITS);

    // AEB: block all actuation
    violation |= GET_BIT(msg, 33U);  // AEB_STATUS
    violation |= GET_BIT(msg, 43U);  // AEB_PREPARE
    violation |= GET_BIT(msg, 47U);  // AEB_BRAKING
    if (violation) {
      tx = false;
    }
  }

  // STEER: safety check
  if (honda_angle_mode && (msg->addr == 0xE4U)) {
    if (honda_angle_tx_violation(msg)) {
      tx = false;
    }
  } else if ((msg->addr == 0xE4U) || (msg->addr == 0x194U)) {
    if (!lateral_controls_allowed()) {
      bool steer_applied = msg->data[0] | msg->data[1];
      if (steer_applied) {
        tx = false;
      }
    }
    // torque config: never the modified-EPS protocol v3 angle marker (0xE4 byte 2 bits 3:2 = 3)
    if ((msg->addr == 0xE4U) && ((msg->data[2] & 0x0CU) == 0x0CU)) {
      tx = false;
    }
  } else {
  }

  // B-CAN turn signal (body BCM): only the exact cancel, or a well-formed start (byte2 must
  // be exactly 0x0F, a fixed control parameter the BCM requires) while a non-zero steering
  // command is permitted (the same condition as the steer check above)
  if (msg_matches(msg, 0x16F118F0U, 0U)) {
    const bool bcan_cancel = (GET_BYTES_64_LE(msg, 0, 8) == 0x0000000000000020ULL);
    const bool bcan_start = (msg->data[0] == 0x30U) &&
                            ((msg->data[1] == 0x0AU) || (msg->data[1] == 0x0BU)) &&
                            (msg->data[2] == 0x0FU) &&
                            (GET_BYTES_64_LE(msg, 3, 5) == 0U);
    if (!bcan_cancel && !((bcan_start) && lateral_controls_allowed())) {
      tx = false;
    }
  }

  // STEER: angle setpoint frames (STEER_CONTROL_ARM == 2, Accord angle-loop EPS) must stay inside the lateral
  // acceleration and jerk limits, checked with the vehicle model on the value as sent
  if ((msg->addr == 0xE4U) && (((msg->data[2] >> 2) & 0x3U) == 2U)) {
    const AngleSteeringLimits HONDA_ACCORD_ANGLE_LIMITS = {
      .max_angle = 4000,  // 400 deg, the EPS clamps its setpoint just above this
      .angle_deg_to_can = 10,
      .frequency = 100U,
    };

    // NOTE: HONDA_ACCORD, must match openpilot's VehicleModel
    const AngleSteeringParams HONDA_ACCORD_ANGLE_PARAMS = {
      .slip_factor = -0.0006999872680281922,  // calc_slip_factor(VM)
      .steer_ratio = 16.33,
      .wheelbase = 2.83,
    };

    const int desired_angle = to_signed((msg->data[0] << 8) | msg->data[1], 16);
    const bool steer_req = GET_BIT(msg, 23U);  // STEER_TORQUE_REQUEST

    bool violation = !honda_angle_setpoint_capable();
    if (!violation) {
      if (!steer_req && (desired_angle == 0)) {
        // request off with a zero field: nothing is commanded, the next request starts from the wheel
        desired_angle_last = SAFETY_CLAMP(angle_meas.values[0], -HONDA_ACCORD_ANGLE_LIMITS.max_angle, HONDA_ACCORD_ANGLE_LIMITS.max_angle);
      } else {
        violation |= steer_angle_cmd_checks_vm(desired_angle, steer_req, HONDA_ACCORD_ANGLE_LIMITS, HONDA_ACCORD_ANGLE_PARAMS);
        violation |= safety_max_limit_check(desired_angle, HONDA_ACCORD_ANGLE_LIMITS.max_angle, -HONDA_ACCORD_ANGLE_LIMITS.max_angle);
      }
    }
    if (violation) {
      tx = false;
    }
  }

  // Bosch supplemental control check
  if (msg->addr == 0xE5U) {
    if ((GET_BYTES_64_LE(msg, 0, 8) & 0x00FFFFFFFFFFFFFFULL) != 0x0000000010800004ULL) {
      tx = false;
    }
  }

  // FORCE CANCEL: safety check only relevant when spamming the cancel button in Bosch HW
  // ensuring that only the cancel button press is sent (VAL 2) when controls are off.
  // This avoids unintended engagements while still allowing resume spam
  if ((msg_matches(msg, 0x296U, bus_buttons) || (honda_mvl_stock && msg_matches(msg, 0x296U, 2U, 4U))) && !controls_allowed) {
    if (((msg->data[0] >> 5) & 0x7U) != 2U) {
      tx = false;
    }
  }

  // Only tester present ("\x02\x3E\x80\x00\x00\x00\x00\x00") allowed on diagnostics address
  if (msg->addr == 0x18DAB0F1U) {
    if (GET_BYTES_64_LE(msg, 0, 8) != 0x0000000000803E02ULL) {
      tx = false;
    }
  }

  // Read-only XCP diagnostic carve-out on radar bus 1 (CONNECT, DISCONNECT, GET_STATUS, GET_SEED, UNLOCK, SHORT_UPLOAD)
  if (msg->addr == 0x1EC00079U) {
    uint8_t cmd = msg->data[0];
    bool allowed_cmd = (cmd == 0xFFU) || (cmd == 0xFEU) || (cmd == 0xFDU) || (cmd == 0xF8U) || (cmd == 0xF7U) || (cmd == 0xF4U);
    if (!allowed_cmd) {
      tx = false;
    }
    if ((cmd == 0xF4U) && ((msg->data[1] < 1U) || (msg->data[1] > 7U) || (msg->data[2] != 0U) || (msg->data[3] != 0U))) {
      tx = false;
    }
  }

  if (msg->addr == 0x200U) {
    tx = tx && honda_interceptor_tx(msg);
  }

  if (tx && honda_mvl_stock && msg_matches(msg, 0x296U, 2U, 4U)) {
    honda_mvl_buttons_fresh = 10U;
  }
  return tx;
}

static safety_config honda_nidec_init(uint16_t param_raw) {
  // the angle bits are independent of every other Nidec option, so the exact-value checks below see the param without them
  honda_angle_reset(GET_FLAG(param_raw, HONDA_PARAM_ANGLE));
  honda_angle_profile = honda_angle_mode ? honda_angle_profile_of(param_raw) : 0U;
  if (honda_angle_mode && (honda_angle_profile == 0U)) {
    honda_angle_profile = HONDA_ANGLE_PROFILE_NONE;
  }
  const uint16_t param = honda_param_without_angle(param_raw);
  honda_mvl_stock = false;
  honda_mvl_buttons_fresh = 0U;
  // 0x1FA is dynamically forwarded based on stock AEB
  // 0xE4 is steering on all cars except CRV and RDX, 0x194 for CRV and RDX,
  // 0x1FA is brake control, 0x30C is acc hud, 0x33D is lkas hud
  static const CanMsg HONDA_N_TX_MSGS[] = {
    {0xE4, 0, 5, .check_relay = true},
    {0x194, 0, 4, .check_relay = true},
    {0x1FA, 0, 8, .check_relay = false},
    {0x30C, 0, 8, .check_relay = true},
    {0x33D, 0, 5, .check_relay = true},
  };

  static const CanMsg HONDA_N_INTERCEPTOR_TX_MSGS[] = {
    {0xE4, 0, 5, .check_relay = true},
    {0x194, 0, 4, .check_relay = true},
    {0x1FA, 0, 8, .check_relay = false},
    {0x30C, 0, 8, .check_relay = true},
    {0x33D, 0, 5, .check_relay = true},
    {0x200, 0, 6, .check_relay = false},
  };
  static const RxCheck interceptor_source = {
    .msg = {{0x201, 0, 6, 50U, .ignore_checksum = true,
             .ignore_counter = true, .ignore_quality_flag = true}, {0}, {0}},
  };
  honda_interceptor_reset((param == 32U) || (param == 36U) ||
    ((alternative_experience == 32) && ((param == 544U) || (param == 548U) || (param == 804U))));
  const uint16_t HONDA_PARAM_NIDEC_ALT = 4;

  honda_hw = HONDA_NIDEC;
  honda_accord_angle = false;
  honda_brake = 0;
  honda_brake_switch_prev = false;
  honda_fwd_brake = false;
  honda_alt_brake_msg = false;
  honda_bosch_long = false;
  honda_bosch_odyssey_long = false;
  honda_bosch_radarless = false;
  honda_bosch_canfd = false;
  honda_rdx_high_gas = false;

  safety_config ret = {0};

  bool enable_nidec_alt = GET_FLAG(param, HONDA_PARAM_NIDEC_ALT);

  if (enable_nidec_alt) {
    // For Nidecs with main on signal on an alternate msg (missing 0x326)
    static const RxCheck honda_nidec_alt_rx_checks[] = {
      HONDA_COMMON_NO_SCM_FEEDBACK_RX_CHECKS(0)
      {.msg = {{0x1FA, 2, 8, 50U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  // BRAKE_COMMAND
    };

    _Static_assert((sizeof(honda_nidec_alt_rx_checks) / sizeof(honda_nidec_alt_rx_checks[0])) <= 5U, "Honda baseline RX capacity");
    ret = honda_copy_rx(honda_nidec_alt_rx_checks, sizeof(honda_nidec_alt_rx_checks) / sizeof(honda_nidec_alt_rx_checks[0]), ret);
  } else {
    // Nidec includes BRAKE_COMMAND
    static const RxCheck honda_nidec_common_rx_checks[] = {
      HONDA_COMMON_RX_CHECKS(0)
      {.msg = {{0x1FA, 2, 8, 50U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  // BRAKE_COMMAND
    };

    _Static_assert((sizeof(honda_nidec_common_rx_checks) / sizeof(honda_nidec_common_rx_checks[0])) <= 5U, "Honda baseline RX capacity");
    ret = honda_copy_rx(honda_nidec_common_rx_checks, sizeof(honda_nidec_common_rx_checks) / sizeof(honda_nidec_common_rx_checks[0]), ret);
  }

  if (honda_angle_mode && (ret.rx_checks_len < 7)) {
    // EPS_LINEAR_ANGLE: the measured angle the angle rule bounds the target against (never steers without it)
    static const RxCheck angle_source = {.msg = {{0x6A2, 0, 8, 100U, .max_counter = 3U, .ignore_quality_flag = true}, {0}, {0}}};
    honda_rx_workspace[ret.rx_checks_len] = angle_source;
    ret.rx_checks_len++;
  }

  if (honda_interceptor && (ret.rx_checks_len < 7)) {
    honda_rx_workspace[ret.rx_checks_len] = interceptor_source;
    ret.rx_checks_len++;
    SET_TX_MSGS(HONDA_N_INTERCEPTOR_TX_MSGS, ret);
  } else {
    SET_TX_MSGS(HONDA_N_TX_MSGS, ret);
  }
  ret = honda_stock_aol_configure(param, true, enable_nidec_alt, 0U, honda_angle_mode, ret);

  return ret;
}

static safety_config honda_bosch_init(uint16_t param_raw) {
  // the angle bits are independent of every other Bosch option, so the exact-value checks below see the param without them.
  // The angle bit with a profile is our angle mode (a vehicle-model row); the angle bit with no profile is the Accord
  // angle-loop EPS firmware (StarPilot's rule), applied only to the classic Bosch base configurations the host can select;
  // anywhere else profile 0 has no row and never steers.
  const uint16_t param = honda_param_without_angle(param_raw);
  const bool angle_bit = GET_FLAG(param_raw, HONDA_PARAM_ANGLE);
  const uint16_t profile = angle_bit ? honda_angle_profile_of(param_raw) : 0U;
  bool accord_base = (param == 0U) || (param == 1U);
#ifdef ALLOW_DEBUG
  accord_base = accord_base || (param == 2U) || (param == 3U) || (param == 2082U) || (param == 2083U);
#endif
  honda_accord_angle = angle_bit && (profile == 0U) && accord_base;
  honda_angle_reset(angle_bit && !honda_accord_angle);
  honda_angle_profile = honda_angle_mode ? profile : 0U;
  if (honda_angle_mode && (honda_angle_profile == 0U)) {
    honda_angle_profile = HONDA_ANGLE_PROFILE_NONE;
  }
  honda_mvl_stock = ((param == 80U) || (param == 81U)) && ((alternative_experience == 0) || (alternative_experience == 32));
  honda_mvl_buttons_fresh = 0U;
  honda_interceptor_reset(false);
  // Bosch
  static const CanMsg HONDA_BOSCH_TX_MSGS[] = {
    {0xE4, 0, 5, .check_relay = true},
    {0xE5, 0, 8, .check_relay = true},
    {0x296, 1, 4, .check_relay = false},
    {0x33D, 0, 5, .check_relay = true},
    {0x33D, 0, 8, .check_relay = true},
    {0x33DA, 0, 5, .check_relay = true},
    {0x33DB, 0, 8, .check_relay = true},
    {0x16F118F0, 0, 8, .check_relay = false},
    {0x1EC00079, 1, 8, .check_relay = false},
  };

  // Bosch w/ gas and brakes
  static const CanMsg HONDA_BOSCH_LONG_TX_MSGS[] = {
    {0xE4, 1, 5, .check_relay = true},
    {0x1DF, 1, 8, .check_relay = true},
    {0x1EF, 1, 8, .check_relay = false},
    {0x1FA, 1, 8, .check_relay = false},
    {0x30C, 1, 8, .check_relay = false},
    {0x33D, 1, 5, .check_relay = true},
    {0x33D, 1, 8, .check_relay = true},
    {0x33DA, 1, 5, .check_relay = true},
    {0x33DB, 1, 8, .check_relay = true},
    {0x39F, 1, 8, .check_relay = false},
    {0x18DAB0F1, 1, 8, .check_relay = false},
    {0x16F118F0, 0, 8, .check_relay = false},
    {0x1EC00079, 1, 8, .check_relay = false},
  };

  static const CanMsg HONDA_MVL_STOCK_TX_MSGS[] = {
    {0xE4, 0, 5, .check_relay = true},
    {0x296, 0, 4, .check_relay = false},
    {0x296, 2, 4, .check_relay = false},
    {0x33D, 0, 8, .check_relay = true},
  };

  // Bosch radarless
  static const CanMsg HONDA_RADARLESS_TX_MSGS[] = {
    {0xE4, 0, 5, .check_relay = true},
    {0x296, 2, 4, .check_relay = false},
    {0x33D, 0, 8, .check_relay = true},
  };

  // Bosch radarless w/ gas and brakes
  static const CanMsg HONDA_RADARLESS_LONG_TX_MSGS[] = {
    {0xE4, 0, 5, .check_relay = true},
    {0x33D, 0, 8, .check_relay = true},
    {0x1C8, 0, 8, .check_relay = true},
    {0x30C, 0, 8, .check_relay = true},
  };

  static const CanMsg HONDA_CANFD_TX_MSGS[] = {
    {0xE4, 0, 5, .check_relay = true},
    {0x296, 0, 4, .check_relay = false},
    {0x33D, 0, 8, .check_relay = true},
  };

  const uint16_t HONDA_PARAM_ALT_BRAKE = 1;
  const uint16_t HONDA_PARAM_RADARLESS = 8;
  const uint16_t HONDA_PARAM_BOSCH_CANFD = 16;

  // Bosch radarless has the powertrain bus on bus 0
  static const RxCheck honda_bosch_pt0_rx_checks[] = {
    HONDA_COMMON_RX_CHECKS(0)
  };

  static const RxCheck honda_bosch_pt0_alt_brake_rx_checks[] = {
    HONDA_COMMON_RX_CHECKS(0)
    HONDA_ALT_BRAKE_ADDR_CHECK(0)
  };

  // Bosch has powertrain on bus 1, verified 0x1A6 does not exist
  static const RxCheck honda_bosch_pt1_rx_checks[] = {
    HONDA_COMMON_RX_CHECKS(1)
  };

  static const RxCheck honda_bosch_pt1_alt_brake_rx_checks[] = {
    HONDA_COMMON_RX_CHECKS(1)
    HONDA_ALT_BRAKE_ADDR_CHECK(1)
  };

  honda_hw = HONDA_BOSCH;
  honda_brake_switch_prev = false;
  honda_bosch_radarless = GET_FLAG(param, HONDA_PARAM_RADARLESS);
  honda_bosch_canfd = GET_FLAG(param, HONDA_PARAM_BOSCH_CANFD);
  // Checking for alternate brake override from safety parameter
  honda_alt_brake_msg = GET_FLAG(param, HONDA_PARAM_ALT_BRAKE);
  honda_rdx_high_gas = false;
  honda_bosch_odyssey_long = false;

  // radar disabled so allow gas/brakes
#ifdef ALLOW_DEBUG
  const uint16_t HONDA_PARAM_BOSCH_LONG = 2;
  const uint16_t HONDA_PARAM_ODYSSEY_LONG = 4;
  honda_bosch_long = GET_FLAG(param, HONDA_PARAM_BOSCH_LONG);
  honda_bosch_odyssey_long = honda_bosch_long && GET_FLAG(param, HONDA_PARAM_ODYSSEY_LONG);
  honda_rdx_high_gas = (param == 131U) || (param == 163U) || (param == 2211U);
  aol_honda_bosch_long = honda_bosch_long && ((param == 34U) || (param == 35U) || (param == 39U) || (param == 163U));
#endif
  if (aol_honda_bosch_long) {
    static const AolSafetyPolicy aol_honda_policy = {
      .reset = aol_honda_reset,
      .host_request = NULL,
      .request_mask = aol_honda_request_mask,
      .permission_mask = aol_honda_permission_mask,
      .rx_invalid = NULL,
    };
    aol_policy = &aol_honda_policy;
  }

  safety_config ret = {0};
  if (honda_bosch_radarless || honda_bosch_canfd) {
    if (honda_alt_brake_msg) {
      _Static_assert((sizeof(honda_bosch_pt0_alt_brake_rx_checks) / sizeof(honda_bosch_pt0_alt_brake_rx_checks[0])) <= 5U, "Honda baseline RX capacity");
    ret = honda_copy_rx(honda_bosch_pt0_alt_brake_rx_checks, sizeof(honda_bosch_pt0_alt_brake_rx_checks) / sizeof(honda_bosch_pt0_alt_brake_rx_checks[0]), ret);
    } else {
      _Static_assert((sizeof(honda_bosch_pt0_rx_checks) / sizeof(honda_bosch_pt0_rx_checks[0])) <= 5U, "Honda baseline RX capacity");
    ret = honda_copy_rx(honda_bosch_pt0_rx_checks, sizeof(honda_bosch_pt0_rx_checks) / sizeof(honda_bosch_pt0_rx_checks[0]), ret);
    }
  } else {
   if (honda_alt_brake_msg) {
     _Static_assert((sizeof(honda_bosch_pt1_alt_brake_rx_checks) / sizeof(honda_bosch_pt1_alt_brake_rx_checks[0])) <= 5U, "Honda baseline RX capacity");
    ret = honda_copy_rx(honda_bosch_pt1_alt_brake_rx_checks, sizeof(honda_bosch_pt1_alt_brake_rx_checks) / sizeof(honda_bosch_pt1_alt_brake_rx_checks[0]), ret);
   } else {
     _Static_assert((sizeof(honda_bosch_pt1_rx_checks) / sizeof(honda_bosch_pt1_rx_checks[0])) <= 5U, "Honda baseline RX capacity");
    ret = honda_copy_rx(honda_bosch_pt1_rx_checks, sizeof(honda_bosch_pt1_rx_checks) / sizeof(honda_bosch_pt1_rx_checks[0]), ret);
   }
  }

  if (honda_angle_mode && (ret.rx_checks_len < 7)) {
    // EPS_LINEAR_ANGLE: the measured angle the angle rule bounds the target against (never steers without it)
    static const RxCheck angle_source[] = {
      {.msg = {{0x6A2, 0, 8, 100U, .max_counter = 3U, .ignore_quality_flag = true}, {0}, {0}}},
      {.msg = {{0x6A2, 1, 8, 100U, .max_counter = 3U, .ignore_quality_flag = true}, {0}, {0}}},
    };
    // STEERING_SENSORS on the gateway profile: 0x6A2 never crosses the Accord's gateway
    static const RxCheck tva_source[] = {
      {.msg = {{0x14A, 0, 8, 100U, .max_counter = 3U, .ignore_quality_flag = true}, {0}, {0}}},
      {.msg = {{0x14A, 1, 8, 100U, .max_counter = 3U, .ignore_quality_flag = true}, {0}, {0}}},
    };
    // the carry profile: 0x156 STEERING_SENSORS (the high bits) here; 0x18F (the low byte) after stock AOL below
    static const RxCheck carry_s156[] = {
      {.msg = {{0x156, 0, 6, 100U, .max_counter = 3U, .ignore_quality_flag = true}, {0}, {0}}},
      {.msg = {{0x156, 1, 6, 100U, .max_counter = 3U, .ignore_quality_flag = true}, {0}, {0}}},
    };
    if (honda_angle_profile == HONDA_ANGLE_PROFILE_TVA) {
      honda_rx_workspace[ret.rx_checks_len] = tva_source[honda_get_pt_bus()];
    } else if (honda_angle_profile == HONDA_ANGLE_PROFILE_CARRY) {
      honda_rx_workspace[ret.rx_checks_len] = carry_s156[honda_get_pt_bus()];
    } else {
      honda_rx_workspace[ret.rx_checks_len] = angle_source[honda_get_pt_bus()];
    }
    ret.rx_checks_len++;
  }

  if (honda_bosch_radarless) {
    if (honda_bosch_long) {
      SET_TX_MSGS(HONDA_RADARLESS_LONG_TX_MSGS, ret);
    } else {
      SET_TX_MSGS(HONDA_RADARLESS_TX_MSGS, ret);
    }
  } else if (honda_bosch_canfd) {
    if (honda_mvl_stock) {
      SET_TX_MSGS(HONDA_MVL_STOCK_TX_MSGS, ret);
    } else if ((param & 64U) == 0U) {
      SET_TX_MSGS(HONDA_CANFD_TX_MSGS, ret);
    } else {
      ret.tx_msgs = NULL;
      ret.tx_msgs_len = 0;
    }
  } else {
    if (honda_bosch_long) {
      SET_TX_MSGS(HONDA_BOSCH_LONG_TX_MSGS, ret);
    } else {
      SET_TX_MSGS(HONDA_BOSCH_TX_MSGS, ret);
    }
  }
  if (((param & 64U) != 0U) && !honda_mvl_stock) {
    ret.tx_msgs = NULL;
    ret.tx_msgs_len = 0;
  }
  ret = honda_stock_aol_configure(param, false, false, honda_get_pt_bus(), honda_angle_mode, ret);
  // the carry profile's low byte rides on 0x18F STEER_STATUS (7 bytes on Bosch). Stock AOL already checks 0x18F (its EPS
  // check, which admits the 7-byte frame); a second check on the same address would never be fed, so add one only without it.
  if (honda_angle_mode && (honda_angle_profile == HONDA_ANGLE_PROFILE_CARRY) && (honda_stock_aol_eps_check() == NULL) &&
      (ret.rx_checks_len < (int)HONDA_RX_WORKSPACE_LEN) && (ret.rx_checks == honda_rx_workspace)) {
    static const RxCheck carry_source[] = {
      {.msg = {{0x18F, 0, 7, 100U, .max_counter = 3U, .ignore_quality_flag = true}, {0}, {0}}},
      {.msg = {{0x18F, 1, 7, 100U, .max_counter = 3U, .ignore_quality_flag = true}, {0}, {0}}},
    };
    honda_rx_workspace[ret.rx_checks_len] = carry_source[honda_get_pt_bus()];
    ret.rx_checks_len++;
  }
  return ret;
}

static bool honda_nidec_fwd_hook(int bus_num, int addr) {
  bool block_msg = false;

  if (bus_num == 2) {
    // forwarded if stock AEB is active
    bool is_brake_msg = addr == 0x1FA;
    block_msg = is_brake_msg && !honda_fwd_brake;
  }

  return block_msg;
}

const safety_hooks honda_nidec_hooks = {
  .init = honda_nidec_init,
  .rx = honda_rx_hook,
  .optional_rx = honda_angle_optional_rx,
  .tx = honda_tx_hook,
  .fwd = honda_nidec_fwd_hook,
  .get_counter = honda_get_counter,
  .get_checksum = honda_get_checksum,
  .compute_checksum = honda_compute_checksum,
};

static bool honda_mvl_stock_fwd_hook(int bus_num, int addr) {
  return honda_mvl_stock && controls_allowed && (honda_mvl_buttons_fresh > 0U) &&
         (bus_num == 0) && (addr == 0x296);
}

// Bosch: every angle source of our angle mode is an RX check, so for it the optional ingress hook only carries 0x18F
// STEER_STATUS (the hard-press latch) on the cars where 0x18F is not one, and never feeds a measured angle.
// The Accord angle-loop EPS (never with honda_angle_mode) takes its wheel angle here for the setpoint check: where a
// request may start from, and what a request-off frame may hold. STEERING_SENSORS is not a required RX check on Honda,
// so it arrives here, and its checksum is verified here.
static void honda_bosch_angle_optional_rx(const CANPacket_t *msg) {
  if (honda_angle_mode && (msg->bus == honda_get_pt_bus())) {
    honda_angle_eps_status(msg);
  }
  if (honda_angle_setpoint_capable() && msg_matches(msg, 0x14AU, honda_get_pt_bus(), 8U) &&
      (honda_get_checksum(msg) == honda_compute_checksum(msg))) {
    // STEER_ANGLE, -0.1 deg: the same units and sign as the 0xE4 setpoint
    update_sample(&angle_meas, to_signed((msg->data[0] << 8) | msg->data[1], 16));
  }
}

const safety_hooks honda_bosch_hooks = {
  .fwd = honda_mvl_stock_fwd_hook,
  .init = honda_bosch_init,
  .rx = honda_rx_hook,
  .optional_rx = honda_bosch_angle_optional_rx,
  .tx = honda_tx_hook,
  .get_counter = honda_get_counter,
  .get_checksum = honda_get_checksum,
  .compute_checksum = honda_compute_checksum,
};

#endif  // SAFETY_MODES_HONDA_H
