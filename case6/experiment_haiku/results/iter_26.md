# Iteration 26 results

**SCORE (torso forward +x displacement after 10s, on the hill): +6.662 m**

- HILL: the ground under the torso at the end is +0.616 m above the starting pad.
- final torso position: x=+6.662 y=-0.084 z=1.120 (started at x=0, y=0, z=0.56)
- final torso roll=+0.05 pitch=-0.09 yaw=+0.09 rad; upside down: False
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

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx  ground  z-ground
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00   +0.00     0.56
 0.5  +0.03  +0.02  0.52  -0.01  -0.01  -0.05  +0.28   +0.00     0.52
 1.0  +0.24  +0.02  0.50  +0.04  -0.00  +0.05  +0.85   +0.00     0.50
 1.5  +0.69  -0.04  0.50  +0.16  +0.03  +0.03  +1.05   +0.01     0.49
 2.0  +0.97  -0.09  0.53  +0.09  -0.04  -0.07  +0.93   +0.05     0.49
 2.5  +1.28  -0.08  0.58  -0.03  -0.12  -0.05  +0.89   +0.07     0.50
 3.0  +1.69  -0.10  0.62  +0.06  -0.05  +0.02  +0.84   +0.12     0.50
 3.5  +2.00  -0.16  0.65  +0.11  -0.06  +0.02  +1.02   +0.18     0.47
 4.0  +2.38  -0.24  0.69  +0.11  -0.00  -0.05  +0.86   +0.18     0.51
 4.5  +2.61  -0.33  0.72  +0.07  -0.02  -0.07  +0.82   +0.21     0.51
 5.0  +2.88  -0.37  0.75  +0.01  -0.11  -0.01  +0.89   +0.24     0.51
 5.5  +3.31  -0.37  0.76  -0.03  -0.09  -0.05  +1.01   +0.28     0.48
 6.0  +3.68  -0.36  0.82  -0.04  -0.12  +0.02  +0.67   +0.30     0.52
 6.5  +4.02  -0.31  0.85  -0.06  -0.12  +0.02  +0.93   +0.37     0.48
 7.0  +4.39  -0.26  0.90  -0.06  -0.10  +0.08  +0.59   +0.39     0.51
 7.5  +4.72  -0.24  0.92  +0.02  -0.11  +0.09  +0.89   +0.42     0.50
 8.0  +5.09  -0.20  0.95  +0.02  -0.08  +0.06  +1.02   +0.46     0.49
 8.5  +5.55  -0.19  1.00  +0.04  -0.05  +0.01  +1.01   +0.50     0.51
 9.0  +5.86  -0.17  1.04  -0.05  -0.15  +0.04  +0.81   +0.56     0.49
 9.5  +6.26  -0.10  1.08  -0.07  -0.11  +0.06  +0.90   +0.58     0.49
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: ...##...##...##...#....##..###...#....##........##...##...##...##..###...##....#...##...##...##...##
FR: .###.###..###..###..###...#...###..###..###..###...#...###..##....#....#...##...###..###...#....#...
BL: .##..###..###...##..###..###...##...##...##...##...##..###...##..###...##...##..###...##...##..##...
BR: ..###...##...##...##...##...##...##..#.#...##...##...##...##...##...##...##...##...##...##...##...##
```

## Per-limb statistics
### FL
- foot contact duty: 0.43
- abd: actual min/mean/max = -0.08/-0.01/+0.04, target min/mean/max = -0.06/-0.01/+0.03, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.90/-0.50/+0.00, target min/mean/max = -0.90/-0.50/-0.14, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.02/+1.65, target min/mean/max = +0.28/+1.01/+1.65, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- controller errors: none
### FR
- foot contact duty: 0.43
- abd: actual min/mean/max = -0.12/-0.05/+0.08, target min/mean/max = -0.06/-0.06/-0.00, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.91/-0.50/+0.00, target min/mean/max = -0.90/-0.50/-0.06, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.02/+1.65, target min/mean/max = +0.13/+1.01/+1.64, mean |tracking error| = 0.11 rad, torque-saturated 0% of the time
- controller errors: none
### BL
- foot contact duty: 0.47
- abd: actual min/mean/max = -0.04/+0.04/+0.10, target min/mean/max = +0.06/+0.06/+0.06, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.92/-0.50/+0.03, target min/mean/max = -0.89/-0.47/+0.12, mean |tracking error| = 0.12 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.03/+1.64, target min/mean/max = +0.28/+1.02/+1.64, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.51
- abd: actual min/mean/max = -0.14/-0.07/+0.05, target min/mean/max = -0.08/-0.08/-0.08, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.89/-0.52/+0.00, target min/mean/max = -0.88/-0.49/-0.02, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.00/+1.63, target min/mean/max = +0.04/+0.99/+1.63, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- controller errors: none
