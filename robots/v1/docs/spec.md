# ATTER v1.0.0: Design Specification

> A quadruped spider robot. Named after "attercop", an old English word for spider.

| | |
|---|---|
| Organisation | `arachnide-labs` |
| Version | 1.0.0 (low budget) |
| Status | Simulation only. The CAD of the whole robot is finished (Fusion file `ATTER_v1.0.0`). The MuJoCo model walks, jumps on the spot and dashes. No physical robot has been built and nothing has been measured on real parts |
| Date | 25 December 2026 |
| CAD | Autodesk Fusion |
| Simulation | MuJoCo |

All dimensions and masses in this document are initial targets. Numbers marked **(est.)** are estimates, to be replaced by measurements or CAD results.

## 1. Goals

ATTER v1.0.0 is a cheap, 3D-printable four-legged robot that can move in every direction.

**Works in simulation**

- Walk forward, backward, left, right and diagonally
- Turn in place
- Walk on flat ground, up a 10° slope and over bumps up to 15 mm. Only the rough gait keeps the torque limits on the slope and crosses the 15 mm bump
- Shift the body uphill on a slope, using the IMU
- Jump on the spot and dash in four directions, for simulation only

**Planned, not implemented yet**

- Set the height and the tilt of the body on command
- Keep the body level with the help of the IMU. On a slope the body now stays parallel to the ground

**Not part of v1.0.0**

- Stairs and running
- Foot contact sensors
- Camera and autonomous navigation
- Motion policies based on reinforcement learning

## 2. Design concept

- **Symmetric octagonal body.** The four legs sit on the diagonal sides (45°, 135°, 225°, 315°), so all directions of travel are equivalent.
- **Four identical legs.** One leg design is printed four times, and one set of spare parts fits every leg.
- **Functional gothic style.** The top plate has a *rose window* pattern. The tibia curves and tapers like a cathedral arch. The holes of the pattern also reduce the mass.
- **Colour:** matte black with purple accents.

## 3. Specification summary

| Parameter | Value |
|---|---|
| Number of legs | 4 |
| Joints per leg | 3 (coxa, femur, tibia) |
| Total actuators | 12 |
| Standing size (L × W × H) | 203 × 203 × 85 mm |
| Body width (side to side) | 116 mm |
| Body centre to foot | 133 mm |
| Distance between neighbouring feet | 188 mm |
| Height of the femur axis when standing | 45 mm |
| Belly clearance to the floor | 32 mm (from CAD) |
| Target mass | at most 450 g |
| Walking speed (trot, simulation) | 12.6 cm/s commanded, 11.9 cm/s real |
| Operating time | 20-30 minutes (est.) |
| Control | WiFi or Bluetooth through the ESP32 |

## 4. Leg geometry

| Link | Length | Definition |
|---|---|---|
| Coxa | 28 mm | Yaw axis to femur axis |
| Femur | 45 mm | Femur axis to tibia axis |
| Tibia | 70 mm | Tibia axis to the tip of the foot |

**Neutral pose**

- Femur raised 30° from horizontal
- Tibia tilted outward 15° from vertical
- Interior knee angle 75°
- Horizontal distance from the femur axis to the foot: 57 mm

**Initial joint ranges**

| Joint | Range | Reason |
|---|---|---|
| Coxa (yaw) | -35° to +35° | A stride of ±25 mm needs about ±16° |
| Femur (pitch) | -20° to +75° | Lifting a foot 30 mm needs about 69° |
| Knee (interior angle) | 45° to 130° | The calculated working range is about 56° to 101° |

Mount the servo horns at the neutral position, so that the joints can move both ways.

## 5. Actuators

Reference servo: **MG90S full metal gear**.

| Parameter | Value |
|---|---|
| Voltage | 4.8-6 V |
| Stall torque | 1.8 kg·cm (4.8 V), 2.2 kg·cm (6 V) |
| No-load speed | 0.08 s/60° (6 V) |
| Current while moving | 100-250 mA |
| Stall current | about 700-860 mA, depending on the datasheet |
| Body dimensions | 22.8 × 12.2 × 28.5 mm |
| Mass | 13.4 g |

The quality of MG90S servos on the market varies. Measure the dimensions and the torque of the purchased units before freezing the CAD.

### Femur torque load

Formula: `torque = (mass / number of feet on the ground) × 5.7 cm`

| Robot mass | 3 feet on the ground | 2 feet on the ground |
|---|---|---|
| 400 g | 0.76 kg·cm (35%) | 1.14 kg·cm (52%) |
| **450 g** | **0.86 kg·cm (39%)** | **1.28 kg·cm (58%)** |
| 500 g | 0.95 kg·cm (43%) | 1.43 kg·cm (65%) |

The percentages are shares of the stall torque of 2.2 kg·cm. The formula is static and assumes an evenly shared load, so the real load while walking can be higher. The simulation checks the load of the moving robot against the torque limits in [section 10](#10-parameters-for-mujoco).

## 6. Mass budget

| Part | Mass |
|---|---|
| 12 MG90S servos | 160.8 g |
| 3D-printed parts | 123 g (CAD, calculated as solid) |
| 2S 1000 mAh battery | 60 g (est.) |
| 2 UBECs | 22 g (est.) |
| 5 V buck converter | 3 g (est.) |
| ESP32 | 10 g (est.) |
| MPU6050 | 2 g (est.) |
| Cables and connectors | 35 g (est.) |
| Screws and inserts | 20 g (est.) |
| **Total** | **about 436 g** |

The margin to the 450 g limit is only about 14 g. If the CAD exceeds the target, reduce the mass of the printed parts first.

## 7. Electronics

| Component | Function |
|---|---|
| ESP32 DevKit V1 Type-C (already owned) | Inverse kinematics, gait, communication and 12 servo PWM channels (LEDC) |
| MPU6050 (GY-521) | Body roll and pitch |
| 2 UBECs, 3 A (max. 5 A), 6 V output | Servo power, each for 2 legs |
| 5 V buck converter | ESP32 power, separate from the servos |
| LiPo 2S 7.4 V 1000 mAh, at least 20C, **at most 72 × 35 × 17 mm** | Power source |
| Switch and fuse | Main power cut-off |

### Power distribution

```text
LiPo 2S -> fuse -> switch -+-> UBEC A (6 V) -> servos of legs 1 and 2
                           +-> UBEC B (6 V) -> servos of legs 3 and 4
                           +-> 5 V buck -----> ESP32 -> 3.3 V -> MPU6050
```

### Servo current budget

| Condition | Per UBEC (6 servos) | Total (12 servos) |
|---|---|---|
| Normal motion | 0.6-1.5 A | 1.2-3.0 A |
| All stalled (0.7 A per servo) | 4.2 A | 8.4 A |

### Wiring rules

- **Do not connect the outputs of the two UBECs.** Make two separate 6 V rails on the distribution board.
- The servo PWM signals come directly from the ESP32 pins (3.3 V). Test with one servo before assembling everything.
- Connect all grounds together.
- Do not power servos from the ESP32 pins.
- Put a capacitor of about 1000 µF on each 6 V rail.

### ESP32 pins

| Leg | Coxa | Femur | Tibia | Power rail |
|---|---|---|---|---|
| 1 (45°) | GPIO 13 | GPIO 27 | GPIO 26 | UBEC A |
| 2 (135°) | GPIO 25 | GPIO 33 | GPIO 32 | UBEC A |
| 3 (225°) | GPIO 23 | GPIO 19 | GPIO 18 | UBEC B |
| 4 (315°) | GPIO 17 | GPIO 16 | GPIO 4 | UBEC B |

| Pin | Function |
|---|---|
| GPIO 21 | I2C SDA (MPU6050, address `0x68`) |
| GPIO 22 | I2C SCL |
| GPIO 34 | Battery voltage reading through a voltage divider |

The strapping pins (0, 2, 5, 12, 15) and GPIO 14 are left unused on purpose, so that the servos do not move erratically or disturb the boot process. Check the pin numbers against the labels on the board before soldering.

### Battery safety

- Stop the robot when the battery reaches 7.0 V (3.5 V per cell).
- Charge only with a balance charger, on a fireproof surface, and always under supervision.
- Do not use a battery that is swollen, leaking or dented.

## 8. Printed parts

| Part | Quantity | Material |
|---|---|---|
| `Body_Upper`: mount for the coxa servos and the electronics | 1 | PETG |
| `Body_Lower`: coxa pegs and battery frame | 1 | PETG |
| `Battery_Door`: battery door at the bottom | 1 | PETG |
| `Rose_Cover`: *rose window* cover | 1 | PETG |
| Coxa | 4 | PETG |
| Outer femur (horn side) | 4 | PETG |
| Inner femur (pivot side, with the bridge) | 4 | PETG |
| Tibia | 4 | PETG |
| Foot | 4 | PETG, covered with rubber or heat shrink against slipping |

**Initial print settings**

- Layer 0.2 mm, 3-4 perimeters, infill 20-30%
- Servo pocket clearance 0.3 mm per side, verified with a test print
- Layers of the femur and the tibia parallel to the length of the link, so that they do not break between layers

### Mass per leg from CAD

Volumes from Fusion, calculated as solid PETG of 1.27 g/cm³.

| Part | Volume | Mass |
|---|---|---|
| Coxa | 5.12 cm³ | 6.5 g |
| Outer femur | 1.72 cm³ | 2.2 g |
| Inner femur | 2.95 cm³ | 3.8 g |
| Tibia | 4.65 cm³ | 5.9 g |
| Foot | 0.42 cm³ | 0.5 g |
| **Total per leg** | **14.87 cm³** | **18.9 g** |

Four legs use about 76 g.

### Body mass from CAD

| Part | Mass |
|---|---|
| `Body_Upper` | 16.5 g |
| `Body_Lower` | 13.4 g |
| `Battery_Door` | 4.4 g |
| `Rose_Cover` | 12.9 g |
| **Total body** | **47.2 g** |

Total printed mass of the robot: 123 g of a 125 g budget.

## 9. Parameters for Fusion

Main parameters in `ATTER_v1.0.0`:

| Name | Value (mm) | Description |
|---|---|---|
| `coxa_len` | 28 | Yaw axis to femur axis |
| `femur_len` | 45 | Femur axis to tibia axis |
| `tibia_len` | 70 | Tibia axis to foot |
| `servo_l`, `servo_w`, `servo_h` | 22.8, 12.2, 28.5 | Measure on the real servo |
| `servo_shaft_off` | 5.9 | Shaft centre to the nearest end of the servo body, measure |
| `servo_tab_l`, `servo_tab_z` | 32.5, 15.9 | Length and height of the servo tabs, measure |
| `horn_z`, `horn_arm`, `horn_w`, `horn_t` | 27.2, 17, 5.8, 1.6 | Position and size of the horn, measure |
| `servo_clear` | 0.3 | Clearance per side |
| `wall` | 2.0 | Wall thickness of the servo mounts |
| `plate_t` | 3.2 | Thickness of the horn plate |

Body: width 116 mm, coxa axes at a radius of 48 mm, top and bottom plates 2.4 mm, cover and battery door 1.6 mm. These body values are not Fusion parameters yet.

Changing a value in the *Change Parameters* dialog does not change the shape automatically. `atter_leg.py` contains only the basic shape. The slimming and the joints are in the Fusion file, not in the script yet.

**Decisions from CAD**

- The coxa servos are mounted upside down, with the shaft facing down. Mounted upright, their underside would be only about 6 mm above the floor.
- The femur consists of two plates joined by M2 screws, so that it can be assembled around the servo.
- Every joint is supported on two sides. Femur and tibia: servo horn and M3 pivot. Coxa: servo horn at the top and a 6.3 mm bearing hole at the bottom.
- **A 6 mm peg on `Body_Lower` fits into the bottom hole of each coxa.** Do not remove it, because this peg carries the bending load of the leg together with the servo shaft.
- The body width grew from 110 to 116 mm, to give the plate enough edge outside the coxa servos.
- The coxa servos are parallel to the sides of the body, which leaves the centre free for the battery and the ESP32.
- The battery is removed through the bottom door. The USB port of the ESP32 can be reached from the front or the back.
- The front of the robot is between leg 1 and leg 4.
- The centre of mass is in the middle of the robot, about 54 mm above the floor (estimate, without cables and screws).
- Test of one leg: 54 poses. Test of the whole robot: 36 uniform poses and 43 random poses with different angles in each leg. None of them had a collision, and the assembly sequence is free of obstructions.
- The knee limit of +45° leaves a gap of about 1-1.5 mm to the femur bridge. At +52° the tibia already collides, so do not widen the range.
- The inward stride is limited to 15 mm, so that a lifted leg does not exceed the knee limit.
- The gap between the battery and the coxa is only 0.6 mm. Choose a battery thinner than 17 mm if there is one.

**Assembly sequence**

1. Attach the horns to the coxa and the femur, then the femur and tibia servos to their mounts.
2. Assemble the inner femur, the M3 pivot, then the outer femur.
3. Insert the coxa servos into `Body_Upper` from above, then tighten them.
4. Set all servos to the centre position, then attach the four legs to the coxa servos.
5. Fit `Body_Lower` from below until its four pegs enter the coxae.
6. Install the electronics, `Rose_Cover`, the battery, then `Battery_Door`.

**Not placed in CAD yet:** fuse, switch, capacitors, power distribution board and cable routes.

**Joint directions in Fusion**

The joint names start with the leg, `L1` to `L4`, for example `L1_J1_Coxa`.

| Joint | Range | Neutral | Positive direction |
|---|---|---|---|
| `J1_Coxa` | -35° to +35° | 0° | Clockwise seen from above |
| `J2_Femur` | -75° to +20° | -30° | Femur down |
| `J3_Knee` | -40° to +45° | +15° | Foot inward |

Interior knee angle = 90° - `J3_Knee`.

**Order of work**

1. Model the servo from measurements of a real unit.
2. (Done) Build one complete leg: coxa, femur, tibia and foot.
3. (Done) Add revolute joints with their angle limits, then check for collisions: 54 poses of the final shape, 0 collisions.
4. (Done) Build the body and attach four legs.
5. (Partly done) Place the electronics and the battery. The cable routes are missing.
6. (Done) Add the gothic pattern.
7. (Done) Check the mass against the 450 g limit.
8. (Done) Export STL and STEP to `robots/v1/cad/`.

## 10. Parameters for MuJoCo

| Parameter | Initial value |
|---|---|
| Actuator | `position` |
| `forcerange` | -0.216 to 0.216 N·m |
| Servo commands | 50 per second, each held for a period and delivered one period late |
| Torque limits (share of stall) | RMS 40%; 100 ms average 50% (terrain and rough 70%); 0.05 s in a row at stall (jump 0.12 s, dash 0.15 s) |
| Torque limits when a test weakens the servos | RMS 50%; 100 ms average 80%; 0.05 s in a row at stall (jump and dash 0.15 s) |
| Maximum no-load speed | 13.1 rad/s |
| Mesh scale from mm | `0.001 0.001 0.001` |
| Collision shapes | Capsules, boxes and spheres |
| Foot friction | 0.8 (est.) |

`forcerange` does not limit the servo speed. The gaits reject a step that needs a joint to move faster than the no-load speed. The values of `kp`, `kv` (damping) and `armature` in `config.yaml` are estimates until a real servo is measured.

**Result of the standing test in MuJoCo:** mass 435 g, centre of mass 55 mm above the floor, and a femur torque of 0.051 N·m (23% of stall) with four feet on the ground.

**The joint directions in MuJoCo and in the code differ from Fusion:** coxa positive is counter-clockwise, femur positive is up (neutral +30°), knee positive is inward (neutral +15°). The full values are in [`config.yaml`](../config.yaml).

## 11. Motion and control

**Trot (main gait).** Two diagonal legs move together. It is the basis of the normal, slow and terrain modes. It is faster than the crawl, but the servo load is higher and the balance is dynamic.

**Crawl.** One foot is lifted while three stay on the ground. In the neutral pose the centre of mass lies exactly on the edge of the support triangle as soon as a foot is lifted. The body therefore has to shift 15-20 mm away from that leg before the foot leaves the ground. The rough mode is a slower crawl with higher steps that uses the IMU. The plain crawl has no key in the teleop: run `python scripts/walk.py --gait crawl`.

### Modes

The keys belong to `scripts/teleop.py`. The user picks the mode; nothing changes it automatically. The real speeds are steady speeds on flat ground at kp 5 and 100% torque.

| Mode | Key | Speed or distance | Limits |
|---|---|---|---|
| Normal | W/A/S/D, Q/E to turn | 12.6 cm/s commanded, 11.9 cm/s real | Flat ground and gentle hills. Gets stuck on bumps of 5 mm |
| Slow | T on / off | 8 cm/s commanded, 7.6 cm/s real | Flat ground |
| Terrain | G on / off | 4 cm/s commanded, 3.9 cm/s real | Crosses 5 and 10 mm bumps, small blocks and a 10° side slope. Breaks the torque limits on blocks and slippery ground |
| Rough | Hold Shift | 1 cm/s commanded, 0.98 cm/s real | 10° slope and 15 mm bump, the limit of v1. Not reliable on bumps with IMU noise |
| Jump | J while standing | Feet rise at least 25 mm (20 mm at 80% torque) | Simulation only. Starts only while standing still and tilted less than 3°, 2 s after the last jump |
| Dash | Hold W, A, S or D and press J | At least 60 mm far and 12 mm high (50 mm and 8 mm at 80% torque) | Simulation only. A walking robot stops first. The limits of the jump apply |

All these speeds are simulated. None has been tested on real servos.

**Control flow**

```text
Command (vx, vy, yaw) -> gait -> foot positions -> 3-joint IK -> angle and speed limits -> PWM
                          ^
              gravity direction from the IMU (crawl and rough gait)
```

The PWM output needs the ESP32 firmware, which does not exist yet. In simulation the targets go to the MuJoCo actuators.

**Terrain limits.** The MG90S sends neither position nor load to the ESP32, and v1.0.0 has no contact sensors. The rough gait estimates a landing from the tilt that the foot causes in the IMU reading. The other gaits do not know when a foot touches the ground.

## 12. Cost estimate

Online listing prices checked on 24 December 2026. Shipping is not included.

| Component | Quantity | Budget target | Upper limit |
|---|---|---|---|
| ESP32 DevKit V1 Type-C | 1 | Already owned | Already owned |
| MG90S full metal gear (12 + 1 spare) | 13 | Rp364,000 | Rp520,000 |
| MPU6050 | 1 | Rp30,000 | Rp60,000 |
| UBEC 3 A / max. 5 A | 2 | Rp120,000 | Rp176,000 |
| 5 V buck converter | 1 | Rp30,000 | Rp35,000 |
| LiPo 2S 1000 mAh, at least 20C | 1 | Rp135,000 | Rp200,000 |
| B3 balance charger | 1 | Rp54,000 | Rp110,000 |
| PETG filament 1 kg (printed at home) | 1 | Rp153,000 | Rp221,000 |
| Cables, screws, switch, fuse, capacitors (est.) | 1 set | Rp80,000 | Rp180,000 |
| **Total** | | **Rp966,000** | **Rp1,502,000** |

**Notes**

- Without the charger, the budget target is Rp912,000.
- There is no cost for a printing service. ATTER uses only about 150 g of the 1 kg of PETG (worth about Rp23,000), so the rest is enough for reprints and the next robot.
- The LiPo price comes from a December 2025 listing, so it needs rechecking the most.
- Do not use a 3C transmitter battery or SG90 servos as substitutes.
- For the first stage, 3 servos and 1 roll of PETG are enough to print one leg, about Rp240,000.

**Price sources**

- [MG90S](https://www.tokopedia.com/find/servo-mg90s)
- [MPU6050](https://www.tokopedia.com/find/sensor-mpu6050)
- [UBEC 5 A and buck converter](https://www.tokopedia.com/find/ubec-5a)
- [UBEC 8 A](https://www.tokopedia.com/find/ubec-8a)
- [LiPo 1000 mAh](https://www.tokopedia.com/find/lipo-1000mah)
- [B3 charger](https://www.tokopedia.com/find/charger-lipo-b3)
- [Sunlu PETG filament](https://www.tokopedia.com/find/filament-petg-sunlu), [other PETG filament](https://www.tokopedia.com/find/filament-petg)
- [MG90S datasheet, AZ-Delivery](https://cdn.shopify.com/s/files/1/1509/1638/files/MG90S_Micro_Servo_Datenblatt_AZ-Delivery_Vertriebs_GmbH.pdf)

## 13. Completion criteria for v1.0.0

**Simulation**

- [x] Walk 2 m in four directions without falling. Test: the `forward`, `backward`, `left` and `right 2 m` runs of `scripts/acceptance.py`, for the trot, slow, terrain and crawl gaits
- [x] Turn 360° in place. Test: the `turn 360 deg` runs of `scripts/acceptance.py`, for the same gaits
- [x] Cross a 10° slope and a 15 mm bump. Tests: `test_climbs_slope_within_torque_budget` and `test_crosses_bump` in `tests/test_gait.py`, and the `slope` and `bump` runs of `scripts/acceptance.py`. Rough gait only; the bump runs have no IMU noise (see [section 15](#15-known-limitations))
- [x] Average torque of every joint below 50% of stall in the crawl. Test: the `crawl` runs of `scripts/acceptance.py`, which limit the highest 100 ms average to 50%
- [x] Model mass matches the CAD. Test: `test_mass_matches_cad_budget` in `tests/test_model.py`, 436 g ± 5 g. The masses of the electronics are estimates

**Before buying all components**

- [ ] Buy 1-2 servos, then measure their dimensions and torque
- [ ] Print and test one complete leg
- [ ] Update the mass, the cost and the parameters in this document

## 14. Risks

| Risk | Response |
|---|---|
| Mass exceeds 450 g | Reduce infill and wall thickness, enlarge the holes of the pattern |
| Servo torque below specification | Test samples, shorten the femur, or move up a servo class |
| ESP32 resets when the servos draw a high current | Separate 5 V buck, capacitors and good grounding |
| Legs wobble because of loose servo gears | Add a shaft support on the side opposite the horn |
| Simulation differs from the real robot | Measure the mass, friction and servo response, then update the MJCF |

## 15. Known limitations

- **Rough gait on bumps.** With 0.1° of IMU noise and four bump positions, it failed 11 of 72 bump runs. It passes `scripts/servo_test.py` at 50 Hz, which has no IMU noise and one bump position. At 100 and 250 Hz it fails there with soft servos (kp 2), see [`servo_test.csv`](servo_test.csv).
- **Normal mode in the arena.** It crosses 4 of the 10 zones: the 5° and 10° hills, the rough ground and the slippery plate. It gets stuck on the bumps, the blocks and the side slope, and it breaks the torque limits in all ten zones.
- **Trot speed.** Commands of 13 cm/s and more fail the tests; 12.6 cm/s is the highest that passes. The switch to terrain mode takes too long, and from 13.5 cm/s mode switches also break the torque limits. At 14 cm/s a knee needs 44.01°, past the 44° that the gait allows.
- **Landing forces are not real forces.** They depend on the stiffness of the simulated floor. The dash lands with up to 2.9 robot weights on the default soft contact (time constant 0.02 s), with 7.0 at 0.01 s and with 14.5 at 0.005 s.
- **Real servos are untested.** Servo gains, armature, friction and the masses of the electronics are estimates. Every result in this document comes from simulation.
