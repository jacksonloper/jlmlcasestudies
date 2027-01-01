# Iteration 29 results

**SCORE (torso forward +x displacement after 10s, on the hill): +6.545 m**

- HILL: the ground under the torso at the end is +0.597 m above the starting pad.
- final torso position: x=+6.545 y=-0.055 z=1.111 (started at x=0, y=0, z=0.56)
- final torso roll=-0.06 pitch=-0.13 yaw=+0.16 rad; upside down: False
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
- iter 23: +6.205 m
- iter 24: +5.133 m
- iter 25: +6.745 m
- iter 26: +6.662 m
- iter 27: +6.934 m
- iter 28: +2.053 m
- iter 29: +6.545 m

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx  ground  z-ground
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00   +0.00     0.56
 0.5  +0.03  +0.02  0.52  +0.01  -0.00  -0.04  +0.24   +0.00     0.52
 1.0  +0.20  +0.01  0.50  +0.04  -0.00  +0.08  +0.79   +0.00     0.50
 1.5  +0.64  -0.03  0.50  +0.16  +0.04  +0.07  +1.11   +0.00     0.49
 2.0  +0.96  -0.08  0.53  +0.15  -0.02  -0.04  +0.99   +0.04     0.49
 2.5  +1.26  -0.15  0.57  +0.15  -0.02  -0.02  +1.00   +0.08     0.49
 3.0  +1.60  -0.25  0.61  +0.13  -0.00  -0.10  +0.96   +0.11     0.50
 3.5  +1.87  -0.33  0.64  +0.08  -0.08  -0.08  +0.94   +0.13     0.51
 4.0  +2.23  -0.36  0.67  +0.01  -0.09  -0.03  +0.96   +0.17     0.50
 4.5  +2.67  -0.37  0.72  +0.03  -0.05  -0.06  +0.90   +0.23     0.49
 5.0  +2.98  -0.39  0.75  -0.01  -0.12  +0.00  +0.90   +0.25     0.50
 5.5  +3.40  -0.37  0.78  -0.02  -0.07  -0.00  +1.01   +0.29     0.48
 6.0  +3.79  -0.37  0.84  -0.00  -0.11  +0.01  +0.80   +0.33     0.51
 6.5  +4.11  -0.33  0.86  -0.04  -0.09  +0.13  +0.91   +0.39     0.48
 7.0  +4.52  -0.27  0.91  +0.00  -0.07  +0.12  +0.78   +0.41     0.50
 7.5  +4.87  -0.26  0.93  +0.10  -0.04  +0.17  +1.00   +0.43     0.50
 8.0  +5.22  -0.26  0.96  +0.13  -0.00  +0.12  +1.07   +0.49     0.47
 8.5  +5.56  -0.27  1.01  +0.06  -0.01  -0.01  +1.02   +0.50     0.51
 9.0  +5.87  -0.21  1.04  -0.12  -0.19  -0.00  +0.67   +0.56     0.48
 9.5  +6.22  -0.12  1.07  -0.19  -0.19  +0.04  +0.59   +0.58     0.49
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: ...##...##...##...#.........#..............##...#....##...##...#....##...#.....#...#....##...##..###
FR: .###.###..###..###..###..###..###..###..###..###..##...###..##....#...##...###..###..##....#....#...
BL: .##.####..###..###...##...##...##...##..###...##..###..###...##..###...##..###...##...##..##...###..
BR: ..###...##...##...##...##..###...##...##...##...##...##...##...##...##...##...##...##...##...##...##
```

## Per-limb statistics
### FL
- foot contact duty: 0.36
- abd: actual min/mean/max = -0.09/-0.01/+0.08, target min/mean/max = -0.06/-0.01/+0.06, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.93/-0.52/+0.00, target min/mean/max = -0.94/-0.52/-0.13, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.04/+1.74, target min/mean/max = +0.28/+1.03/+1.73, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- controller errors: none
### FR
- foot contact duty: 0.44
- abd: actual min/mean/max = -0.13/-0.05/+0.08, target min/mean/max = -0.06/-0.06/-0.00, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.98/-0.51/+0.00, target min/mean/max = -0.96/-0.52/-0.06, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.06/+1.75, target min/mean/max = +0.13/+1.04/+1.75, mean |tracking error| = 0.12 rad, torque-saturated 0% of the time
- controller errors: none
### BL
- foot contact duty: 0.46
- abd: actual min/mean/max = -0.06/+0.04/+0.12, target min/mean/max = +0.06/+0.06/+0.06, mean |tracking error| = 0.03 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -1.00/-0.50/+0.04, target min/mean/max = -0.95/-0.47/+0.12, mean |tracking error| = 0.12 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.04/+1.73, target min/mean/max = +0.28/+1.03/+1.72, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.52
- abd: actual min/mean/max = -0.15/-0.06/+0.05, target min/mean/max = -0.08/-0.08/-0.08, mean |tracking error| = 0.03 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.92/-0.53/+0.00, target min/mean/max = -0.91/-0.51/-0.02, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.02/+1.69, target min/mean/max = +0.04/+1.02/+1.70, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- controller errors: none
