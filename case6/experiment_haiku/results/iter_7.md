# Iteration 7 results

**SCORE (torso forward +x displacement after 10s): +7.869 m**

- final torso position: x=+7.869 y=+1.601 z=0.501 (started at x=0, y=0, z=0.56)
- final torso roll=-0.08 pitch=+0.00 yaw=+0.13 rad; upside down: False
- fraction of time torso (belly/back) was touching the ground: 0.00

## Score history (all iterations so far)
- iter 1: -0.138 m
- iter 2: +7.849 m
- iter 3: -0.552 m
- iter 4: +7.435 m
- iter 5: +8.044 m
- iter 6: +8.345 m
- iter 7: +7.869 m

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00
 0.5  +0.04  +0.05  0.50  -0.12  -0.07  -0.03  +0.51
 1.0  +0.29  +0.12  0.49  -0.11  +0.04  +0.33  +0.31
 1.5  +0.64  +0.08  0.49  +0.15  +0.11  +0.29  +1.08
 2.0  +0.93  +0.13  0.50  +0.08  +0.10  +0.19  +0.84
 2.5  +1.28  +0.24  0.50  -0.04  +0.00  +0.15  +1.01
 3.0  +1.73  +0.34  0.50  -0.08  +0.01  +0.18  +0.84
 3.5  +2.19  +0.42  0.50  +0.01  +0.04  +0.20  +1.09
 4.0  +2.63  +0.52  0.50  +0.01  +0.04  +0.13  +1.05
 4.5  +3.06  +0.64  0.50  -0.07  +0.01  +0.12  +0.93
 5.0  +3.50  +0.71  0.50  -0.04  +0.04  +0.20  +0.86
 5.5  +3.93  +0.77  0.50  +0.04  +0.06  +0.13  +1.15
 6.0  +4.36  +0.87  0.50  -0.05  +0.01  +0.10  +0.95
 6.5  +4.81  +0.95  0.50  -0.08  +0.01  +0.14  +0.89
 7.0  +5.26  +1.01  0.50  +0.01  +0.05  +0.17  +1.06
 7.5  +5.69  +1.10  0.50  +0.03  +0.05  +0.15  +1.07
 8.0  +6.12  +1.23  0.50  -0.06  +0.01  +0.13  +0.97
 8.5  +6.54  +1.32  0.50  -0.07  +0.03  +0.21  +0.79
 9.0  +6.99  +1.38  0.50  +0.05  +0.06  +0.18  +1.17
 9.5  +7.42  +1.49  0.50  -0.01  +0.03  +0.15  +0.99
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: ...##.#####..#....#....##..###...##...##...##..###...##...##..####..##...##...##..###...##...##...##
FR: .##...#....#...###..###...#....##..###..###...#...###..###...#....##..###..###...#...###..###..###..
BL: .##..##...###...#....##..###..###...##...##..###...##...##..###..###...##...##..###..###...##...##..
BR: ..###.......#....#.#...##...##....#..#.#....#....#..#.#....#....#....#....#....#.........#....#....#
```

## Per-limb statistics
### FL
- foot contact duty: 0.51
- abd: actual min/mean/max = -0.18/-0.01/+0.06, target min/mean/max = -0.06/+0.01/+0.05, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.78/-0.43/+0.05, target min/mean/max = -0.78/-0.45/-0.10, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.92/+1.37, target min/mean/max = +0.49/+0.89/+1.38, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- controller errors: none
### FR
- foot contact duty: 0.43
- abd: actual min/mean/max = -0.14/-0.06/+0.12, target min/mean/max = -0.06/-0.06/-0.00, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.89/-0.50/+0.00, target min/mean/max = -0.86/-0.50/-0.06, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.01/+1.54, target min/mean/max = +0.13/+1.00/+1.53, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- controller errors: none
### BL
- foot contact duty: 0.45
- abd: actual min/mean/max = -0.03/+0.05/+0.11, target min/mean/max = +0.06/+0.06/+0.06, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.78/-0.49/+0.00, target min/mean/max = -0.73/-0.48/-0.10, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.06/+1.39, target min/mean/max = +0.28/+1.04/+1.38, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.34
- abd: actual min/mean/max = -0.13/-0.07/+0.05, target min/mean/max = -0.08/-0.08/-0.08, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.73/-0.38/+0.00, target min/mean/max = -0.71/-0.38/-0.03, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.77/+1.30, target min/mean/max = +0.26/+0.76/+1.29, mean |tracking error| = 0.11 rad, torque-saturated 1% of the time
- controller errors: none
