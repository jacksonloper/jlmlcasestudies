# Iteration 25 results

**SCORE (torso forward +x displacement after 10s, on the hill): +6.745 m**

- HILL: the ground under the torso at the end is +0.619 m above the starting pad.
- final torso position: x=+6.745 y=-0.110 z=1.121 (started at x=0, y=0, z=0.56)
- final torso roll=+0.08 pitch=-0.07 yaw=+0.04 rad; upside down: False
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

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx  ground  z-ground
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00   +0.00     0.56
 0.5  +0.02  +0.02  0.52  +0.01  -0.01  -0.03  +0.19   +0.00     0.52
 1.0  +0.16  +0.01  0.50  +0.03  -0.01  +0.06  +0.65   +0.00     0.50
 1.5  +0.56  -0.02  0.50  +0.14  +0.04  +0.07  +1.05   +0.00     0.50
 2.0  +0.86  -0.03  0.53  +0.12  -0.05  -0.00  +0.99   +0.03     0.50
 2.5  +1.19  -0.03  0.56  +0.02  -0.08  -0.04  +0.98   +0.07     0.49
 3.0  +1.60  -0.04  0.61  +0.02  -0.09  -0.03  +0.85   +0.11     0.50
 3.5  +1.93  -0.06  0.65  +0.01  -0.10  -0.03  +0.99   +0.17     0.48
 4.0  +2.39  -0.09  0.69  +0.08  -0.01  -0.07  +0.96   +0.18     0.51
 4.5  +2.70  -0.13  0.72  +0.03  -0.11  -0.03  +0.89   +0.22     0.50
 5.0  +3.07  -0.13  0.76  -0.00  -0.08  -0.08  +1.03   +0.27     0.49
 5.5  +3.48  -0.17  0.80  +0.04  -0.05  -0.04  +0.71   +0.30     0.51
 6.0  +3.76  -0.24  0.83  +0.10  -0.06  -0.00  +0.95   +0.32     0.51
 6.5  +4.11  -0.27  0.86  +0.00  -0.07  -0.03  +0.99   +0.38     0.48
 7.0  +4.50  -0.26  0.91  -0.03  -0.10  -0.03  +0.73   +0.41     0.50
 7.5  +4.82  -0.23  0.94  -0.06  -0.15  +0.03  +0.84   +0.43     0.51
 8.0  +5.21  -0.17  0.96  -0.07  -0.14  +0.04  +0.78   +0.48     0.48
 8.5  +5.63  -0.17  1.02  +0.08  -0.03  +0.08  +0.99   +0.51     0.51
 9.0  +5.94  -0.16  1.05  +0.02  -0.10  +0.08  +0.92   +0.58     0.48
 9.5  +6.33  -0.10  1.09  -0.02  -0.08  +0.03  +0.92   +0.59     0.50
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: ...##...##...##...##...##...##...##...##...##...##..###........#....##...##...##...##...##...##...##
FR: .###.###..###..###..###..###..###...#...###..###...#...##...###..###...#....#....#...###..##....#...
BL: .#######..###..###...##..###...##..###...##...##..###...##...##...##...##..###..###...##...##..###..
BR: ..###...##...##...##...##...##...##...##...##...##...##...##...##...##...##...##...##...##...##...##
```

## Per-limb statistics
### FL
- foot contact duty: 0.44
- abd: actual min/mean/max = -0.07/-0.01/+0.04, target min/mean/max = -0.05/-0.01/+0.02, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.87/-0.50/+0.00, target min/mean/max = -0.87/-0.50/-0.14, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.01/+1.62, target min/mean/max = +0.28/+1.00/+1.63, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- controller errors: none
### FR
- foot contact duty: 0.45
- abd: actual min/mean/max = -0.12/-0.05/+0.06, target min/mean/max = -0.06/-0.06/-0.00, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.91/-0.50/+0.00, target min/mean/max = -0.90/-0.50/-0.06, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.01/+1.65, target min/mean/max = +0.13/+1.00/+1.64, mean |tracking error| = 0.11 rad, torque-saturated 0% of the time
- controller errors: none
### BL
- foot contact duty: 0.48
- abd: actual min/mean/max = -0.03/+0.05/+0.10, target min/mean/max = +0.06/+0.06/+0.06, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.92/-0.49/+0.00, target min/mean/max = -0.88/-0.47/+0.08, mean |tracking error| = 0.11 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.03/+1.65, target min/mean/max = +0.28/+1.03/+1.64, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.52
- abd: actual min/mean/max = -0.14/-0.07/+0.03, target min/mean/max = -0.08/-0.08/-0.08, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.89/-0.52/+0.00, target min/mean/max = -0.87/-0.50/-0.02, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.01/+1.62, target min/mean/max = +0.04/+1.00/+1.62, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- controller errors: none
