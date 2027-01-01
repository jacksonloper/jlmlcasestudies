# Iteration 22 results

**SCORE (torso forward +x displacement after 10s, on the hill): +6.334 m**

- HILL: the ground under the torso at the end is +0.568 m above the starting pad.
- final torso position: x=+6.334 y=+0.412 z=1.091 (started at x=0, y=0, z=0.56)
- final torso roll=+0.01 pitch=-0.03 yaw=+0.27 rad; upside down: False
- fraction of time torso (belly/back) was touching the ground: 0.00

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

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx  ground  z-ground
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00   +0.00     0.56
 0.5  +0.02  +0.01  0.52  +0.01  -0.00  -0.01  +0.09   +0.00     0.52
 1.0  +0.08  +0.00  0.51  +0.03  -0.02  +0.05  +0.49   +0.00     0.51
 1.5  +0.40  -0.00  0.50  +0.10  +0.04  +0.09  +0.95   +0.00     0.50
 2.0  +0.74  +0.00  0.52  +0.10  -0.02  +0.05  +1.01   +0.02     0.50
 2.5  +1.07  +0.03  0.55  +0.00  -0.09  +0.00  +0.95   +0.06     0.49
 3.0  +1.44  +0.05  0.60  -0.01  -0.13  +0.01  +0.77   +0.08     0.52
 3.5  +1.79  +0.04  0.62  +0.07  -0.03  +0.06  +1.06   +0.14     0.48
 4.0  +2.15  +0.07  0.67  +0.00  -0.08  +0.01  +0.92   +0.17     0.50
 4.5  +2.50  +0.13  0.71  -0.07  -0.17  +0.03  +0.73   +0.21     0.50
 5.0  +2.88  +0.19  0.73  -0.13  -0.17  -0.03  +0.75   +0.26     0.48
 5.5  +3.30  +0.18  0.78  +0.05  -0.04  +0.10  +0.91   +0.27     0.51
 6.0  +3.58  +0.19  0.82  +0.01  -0.11  +0.05  +0.88   +0.32     0.50
 6.5  +3.96  +0.26  0.86  -0.07  -0.12  +0.03  +0.85   +0.36     0.50
 7.0  +4.36  +0.27  0.89  -0.00  -0.12  +0.02  +0.77   +0.39     0.50
 7.5  +4.72  +0.25  0.92  +0.11  -0.02  +0.08  +1.06   +0.43     0.48
 8.0  +5.06  +0.23  0.95  +0.07  -0.03  -0.03  +1.00   +0.47     0.49
 8.5  +5.38  +0.25  1.01  -0.01  -0.11  -0.03  +0.84   +0.49     0.52
 9.0  +5.74  +0.30  1.03  -0.09  -0.16  -0.01  +0.83   +0.55     0.48
 9.5  +6.09  +0.39  1.06  -0.19  -0.21  +0.01  +0.58   +0.56     0.50
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: .#.##...##...##...##...##...##....#...##...##...##...##....#...##...##....#...#....##...##...##..###
FR: .#######..###..###..###..###..##...###..##....#....#...###...#....#...##...###..###...#....#....#...
BL: .#######..###..###...##..###...##...##...##..###..###...##...##..###...##..###...##...##..##...##...
BR: ..###...##...##...##...##...##...##...##...##...##...##...##...##...##...##...##...##...##...##....#
```

## Per-limb statistics
### FL
- foot contact duty: 0.44
- abd: actual min/mean/max = -0.17/-0.00/+0.07, target min/mean/max = -0.04/-0.00/+0.06, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.88/-0.48/+0.00, target min/mean/max = -0.88/-0.48/-0.14, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.98/+1.63, target min/mean/max = +0.28/+0.96/+1.63, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- controller errors: none
### FR
- foot contact duty: 0.41
- abd: actual min/mean/max = -0.12/-0.05/+0.05, target min/mean/max = -0.06/-0.06/-0.00, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.91/-0.49/+0.00, target min/mean/max = -0.90/-0.50/-0.06, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.01/+1.65, target min/mean/max = +0.13/+1.00/+1.64, mean |tracking error| = 0.11 rad, torque-saturated 0% of the time
- controller errors: none
### BL
- foot contact duty: 0.48
- abd: actual min/mean/max = -0.06/+0.04/+0.12, target min/mean/max = +0.06/+0.06/+0.06, mean |tracking error| = 0.03 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.99/-0.51/+0.00, target min/mean/max = -0.96/-0.47/-0.02, mean |tracking error| = 0.13 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.03/+1.73, target min/mean/max = +0.28/+1.03/+1.73, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.50
- abd: actual min/mean/max = -0.14/-0.07/+0.02, target min/mean/max = -0.08/-0.08/-0.08, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.87/-0.51/+0.00, target min/mean/max = -0.86/-0.49/-0.02, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.99/+1.60, target min/mean/max = +0.04/+0.98/+1.61, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- controller errors: none
