# Iteration 24 results

**SCORE (torso forward +x displacement after 10s, on the hill): +5.133 m**

- HILL: the ground under the torso at the end is +0.486 m above the starting pad.
- final torso position: x=+5.133 y=-2.031 z=0.576 (started at x=0, y=0, z=0.56)
- final torso roll=+2.82 pitch=-0.11 yaw=+0.58 rad; upside down: True
- fraction of time torso (belly/back) was touching the ground: 0.03

## Score history (all iterations so far) -- iterations 1-10 flat ground, 11-13 a pole, 14-20 a ball in a dish, 21 on the hill
- iter 1: -0.138 m
- iter 2: +7.849 m
- iter 3: -0.552 m
- iter 4: +7.435 m
- iter 5: +8.044 m
- iter 6: +8.345 m
- iter 7: +7.869 m
- iter 8: +8.345 m
- iter 9: +8.345 m
- iter 10: +8.345 m
- iter 11: +7.712 m
- iter 12: +8.119 m
- iter 13: +7.164 m
- iter 14: +0.069 m
- iter 15: +4.335 m
- iter 16: +4.335 m
- iter 17: +4.335 m
- iter 18: +4.335 m
- iter 19: +4.742 m
- iter 20: +5.021 m
- iter 21: +4.474 m
- iter 22: +6.334 m
- iter 23: +6.205 m
- iter 24: +5.133 m

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx  ground  z-ground
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00   +0.00     0.56
 0.5  +0.02  +0.02  0.52  +0.01  -0.01  -0.04  +0.14   +0.00     0.52
 1.0  +0.16  -0.03  0.50  +0.06  +0.02  +0.03  +0.82   +0.00     0.50
 1.5  +0.60  -0.08  0.49  +0.11  +0.04  -0.01  +1.13   +0.00     0.49
 2.0  +0.94  -0.10  0.53  +0.05  -0.07  -0.12  +0.99   +0.04     0.49
 2.5  +1.30  -0.11  0.57  -0.04  -0.13  -0.17  +0.97   +0.07     0.50
 3.0  +1.75  -0.16  0.63  +0.01  -0.08  -0.08  +1.00   +0.12     0.50
 3.5  +2.18  -0.23  0.65  +0.04  -0.05  -0.11  +1.18   +0.17     0.49
 4.0  +2.57  -0.24  0.71  -0.06  -0.14  -0.15  +0.83   +0.20     0.51
 4.5  +2.94  -0.23  0.76  -0.13  -0.20  -0.08  +0.84   +0.25     0.51
 5.0  +3.34  -0.21  0.79  -0.09  -0.15  +0.01  +0.81   +0.30     0.49
 5.5  +3.73  -0.19  0.83  -0.09  -0.17  -0.01  +0.96   +0.32     0.51
 6.0  +4.18  -0.13  0.87  -0.13  -0.18  +0.01  +0.88   +0.37     0.50
 6.5  +4.61  -0.10  0.92  -0.05  -0.15  +0.06  +0.89   +0.41     0.51
 7.0  +4.98  -0.10  0.95  -0.03  -0.08  +0.02  +0.86   +0.46     0.49
 7.5  +5.41  -0.28  0.97  +0.13  +0.04  -0.07  +0.95   +0.49     0.48
 8.0  +5.58  -0.41  1.06  +0.17  +0.06  -0.12  +0.33   +0.51     0.56
 8.5  +5.53  -0.69  1.05  +0.28  +0.27  -0.06  +0.02   +0.51     0.54
 9.0  +5.30  -1.13  0.99  +0.45  +0.18  +0.14  -0.46   +0.49     0.50
 9.5  +5.09  -1.83  0.79  +1.48  -0.11  +0.66  -0.09   +0.48     0.31
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: ...##....#...##...##...##...##...##...##...##...##...##...##...##....#....#...#.....#...............
FR: .###.###..###..###..###...##..###..###...#....#....#....#....#....#...###..###..##...###.##.#.......
BL: .#######..###..###..###..###...##..###..###..###..###..###..###...##..###...#....#..................
BR: ..###...##...##...##...##...##...##...##...##...##...##...##...##....#.......#...##....#...###......
```

## Per-limb statistics
### FL
- foot contact duty: 0.34
- abd: actual min/mean/max = -0.39/+0.02/+0.13, target min/mean/max = -0.25/+0.01/+0.12, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -1.07/-0.53/+0.00, target min/mean/max = -1.04/-0.53/-0.10, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.07/+1.92, target min/mean/max = +0.27/+1.06/+1.90, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- controller errors: none
### FR
- foot contact duty: 0.40
- abd: actual min/mean/max = -0.23/-0.05/+0.24, target min/mean/max = -0.06/-0.06/-0.00, mean |tracking error| = 0.03 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -1.01/-0.45/+0.19, target min/mean/max = -0.91/-0.46/+0.16, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = -0.02/+0.93/+1.66, target min/mean/max = +0.04/+0.92/+1.64, mean |tracking error| = 0.13 rad, torque-saturated 1% of the time
- controller errors: none
### BL
- foot contact duty: 0.42
- abd: actual min/mean/max = -0.00/+0.08/+0.16, target min/mean/max = +0.09/+0.09/+0.09, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.95/-0.47/+0.10, target min/mean/max = -0.90/-0.44/+0.11, mean |tracking error| = 0.12 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.97/+1.66, target min/mean/max = +0.28/+0.97/+1.65, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.42
- abd: actual min/mean/max = -0.18/-0.09/+0.18, target min/mean/max = -0.10/-0.10/-0.10, mean |tracking error| = 0.03 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.95/-0.47/+0.20, target min/mean/max = -0.90/-0.45/+0.10, mean |tracking error| = 0.11 rad, torque-saturated 1% of the time
- knee: actual min/mean/max = -0.12/+0.92/+1.73, target min/mean/max = +0.04/+0.90/+1.66, mean |tracking error| = 0.14 rad, torque-saturated 3% of the time
- controller errors: none
