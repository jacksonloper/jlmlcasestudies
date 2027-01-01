# Iteration 27 results

**SCORE (torso forward +x displacement after 10s, on the hill): +6.934 m**

- HILL: the ground under the torso at the end is +0.639 m above the starting pad.
- final torso position: x=+6.934 y=-0.446 z=1.147 (started at x=0, y=0, z=0.56)
- final torso roll=+0.01 pitch=-0.13 yaw=+0.04 rad; upside down: False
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

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx  ground  z-ground
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00   +0.00     0.56
 0.5  +0.02  +0.02  0.52  +0.01  -0.01  -0.03  +0.22   +0.00     0.52
 1.0  +0.20  -0.01  0.50  +0.07  +0.01  +0.08  +0.76   +0.00     0.50
 1.5  +0.61  -0.06  0.50  +0.16  +0.05  +0.02  +1.12   +0.00     0.50
 2.0  +0.91  -0.10  0.53  +0.12  -0.04  -0.06  +0.97   +0.04     0.49
 2.5  +1.23  -0.12  0.57  +0.03  -0.08  -0.07  +0.98   +0.07     0.50
 3.0  +1.67  -0.17  0.62  +0.07  -0.06  -0.05  +1.00   +0.11     0.51
 3.5  +2.02  -0.22  0.65  +0.08  -0.08  -0.01  +1.03   +0.18     0.47
 4.0  +2.46  -0.28  0.69  +0.11  +0.00  -0.07  +1.14   +0.18     0.51
 4.5  +2.80  -0.29  0.74  -0.03  -0.13  -0.05  +0.85   +0.24     0.50
 5.0  +3.21  -0.27  0.76  -0.05  -0.13  -0.03  +0.92   +0.28     0.48
 5.5  +3.65  -0.30  0.80  +0.10  -0.04  +0.05  +0.94   +0.29     0.51
 6.0  +3.92  -0.34  0.84  +0.10  -0.07  +0.02  +0.93   +0.35     0.49
 6.5  +4.30  -0.37  0.88  +0.09  -0.04  -0.03  +1.08   +0.38     0.50
 7.0  +4.71  -0.38  0.91  +0.04  -0.05  -0.08  +1.03   +0.41     0.50
 7.5  +5.07  -0.38  0.95  -0.05  -0.15  -0.08  +0.80   +0.46     0.49
 8.0  +5.47  -0.39  1.00  +0.00  -0.09  -0.01  +0.96   +0.50     0.50
 8.5  +5.89  -0.41  1.03  +0.06  -0.06  -0.03  +1.03   +0.53     0.49
 9.0  +6.20  -0.39  1.06  -0.04  -0.14  -0.02  +0.78   +0.57     0.49
 9.5  +6.64  -0.45  1.10  +0.11  +0.02  +0.00  +1.11   +0.61     0.48
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: ...##...##...##...##....#...##...#....##...##...##...##....#...##...##...##...##...##...#....##...##
FR: .###.###..###..###..###..###..###..###..###...#....#...###..###..###..###...#....##..###...#...###..
BL: .##.####..###..###..###..###...##..###...##...##..###...##...##...##..###..###...##..###..###...##..
BR: ..###...##...##...##...##...##...##...##...##...##...##...##...##...##...##...##...##...##...##...##
```

## Per-limb statistics
### FL
- foot contact duty: 0.38
- abd: actual min/mean/max = -0.08/-0.01/+0.04, target min/mean/max = -0.06/-0.01/+0.02, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.94/-0.53/+0.00, target min/mean/max = -0.94/-0.52/-0.14, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.05/+1.72, target min/mean/max = +0.28/+1.04/+1.72, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- controller errors: none
### FR
- foot contact duty: 0.47
- abd: actual min/mean/max = -0.11/-0.05/+0.08, target min/mean/max = -0.06/-0.06/-0.00, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.97/-0.50/+0.00, target min/mean/max = -0.95/-0.51/-0.06, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.05/+1.73, target min/mean/max = +0.13/+1.03/+1.72, mean |tracking error| = 0.12 rad, torque-saturated 0% of the time
- controller errors: none
### BL
- foot contact duty: 0.48
- abd: actual min/mean/max = -0.04/+0.04/+0.10, target min/mean/max = +0.06/+0.06/+0.06, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.92/-0.49/+0.01, target min/mean/max = -0.88/-0.47/+0.11, mean |tracking error| = 0.11 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.03/+1.66, target min/mean/max = +0.28/+1.03/+1.65, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.53
- abd: actual min/mean/max = -0.14/-0.06/+0.04, target min/mean/max = -0.08/-0.08/-0.08, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.92/-0.53/+0.00, target min/mean/max = -0.91/-0.51/-0.02, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.03/+1.68, target min/mean/max = +0.04/+1.02/+1.69, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- controller errors: none
