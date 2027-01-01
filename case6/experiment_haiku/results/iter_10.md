# Iteration 10 results

**SCORE (torso forward +x displacement after 10s): +8.345 m**

- final torso position: x=+8.345 y=-0.560 z=0.485 (started at x=0, y=0, z=0.56)
- final torso roll=-0.01 pitch=-0.01 yaw=-0.24 rad; upside down: False
- fraction of time torso (belly/back) was touching the ground: 0.00

## Score history (all iterations so far)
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

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00
 0.5  +0.04  +0.05  0.50  -0.12  -0.07  -0.03  +0.50
 1.0  +0.28  +0.11  0.49  -0.09  +0.05  +0.29  +0.32
 1.5  +0.62  +0.06  0.49  +0.17  +0.11  +0.28  +1.05
 2.0  +0.87  +0.10  0.50  +0.08  +0.10  +0.15  +0.77
 2.5  +1.21  +0.19  0.50  -0.03  -0.00  +0.10  +1.03
 3.0  +1.67  +0.25  0.49  -0.06  -0.01  +0.12  +0.87
 3.5  +2.13  +0.28  0.48  +0.05  +0.02  +0.13  +1.11
 4.0  +2.54  +0.32  0.49  +0.04  +0.01  +0.01  +1.00
 4.5  +2.99  +0.33  0.49  +0.01  -0.00  -0.06  +1.06
 5.0  +3.47  +0.30  0.49  -0.01  -0.01  -0.08  +1.06
 5.5  +3.96  +0.26  0.48  +0.00  -0.01  -0.10  +1.08
 6.0  +4.44  +0.21  0.49  +0.01  -0.00  -0.15  +1.08
 6.5  +4.92  +0.14  0.49  -0.00  -0.01  -0.18  +1.09
 7.0  +5.41  +0.06  0.49  -0.01  -0.01  -0.19  +1.08
 7.5  +5.90  -0.03  0.49  -0.01  -0.01  -0.19  +1.09
 8.0  +6.39  -0.13  0.49  -0.00  -0.01  -0.21  +1.09
 8.5  +6.88  -0.23  0.49  -0.00  -0.01  -0.23  +1.09
 9.0  +7.37  -0.33  0.49  -0.01  -0.01  -0.24  +1.08
 9.5  +7.86  -0.45  0.49  -0.01  -0.01  -0.24  +1.08
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: ...##.####...#....#....##..###...##...##...##...##...##...##...##...##...##...##...##...##...##...##
FR: .##...#...##...###..###...#...###..###..###..###..###..###..###..###..###..###..###..###..###..###..
BL: .##..##...###...#....##..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..
BR: ..###....#..#.#..#.#...##...##...##..###...##...##...##...##...##...##...##...##...##...##...##...##
```

## Per-limb statistics
### FL
- foot contact duty: 0.48
- abd: actual min/mean/max = -0.18/-0.01/+0.06, target min/mean/max = -0.06/-0.00/+0.05, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.77/-0.47/+0.04, target min/mean/max = -0.78/-0.47/-0.11, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.95/+1.38, target min/mean/max = +0.50/+0.93/+1.39, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- controller errors: none
### FR
- foot contact duty: 0.47
- abd: actual min/mean/max = -0.13/-0.06/+0.12, target min/mean/max = -0.06/-0.06/-0.00, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.89/-0.51/+0.00, target min/mean/max = -0.87/-0.50/-0.06, mean |tracking error| = 0.11 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.00/+1.54, target min/mean/max = +0.13/+0.99/+1.53, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- controller errors: none
### BL
- foot contact duty: 0.47
- abd: actual min/mean/max = -0.03/+0.05/+0.10, target min/mean/max = +0.06/+0.06/+0.06, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.78/-0.48/+0.00, target min/mean/max = -0.73/-0.48/-0.10, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.06/+1.39, target min/mean/max = +0.28/+1.04/+1.38, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.52
- abd: actual min/mean/max = -0.14/-0.08/+0.05, target min/mean/max = -0.08/-0.08/-0.08, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.73/-0.44/+0.00, target min/mean/max = -0.73/-0.45/-0.07, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.92/+1.31, target min/mean/max = +0.38/+0.90/+1.32, mean |tracking error| = 0.09 rad, torque-saturated 1% of the time
- controller errors: none
