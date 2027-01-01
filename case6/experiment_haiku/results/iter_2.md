# Iteration 2 results

**SCORE (torso forward +x displacement after 10s): +7.849 m**

- final torso position: x=+7.849 y=-1.348 z=0.502 (started at x=0, y=0, z=0.56)
- final torso roll=-0.01 pitch=+0.03 yaw=-0.38 rad; upside down: False
- fraction of time torso (belly/back) was touching the ground: 0.00

## Score history (all iterations so far)
- iter 1: -0.138 m
- iter 2: +7.849 m

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00
 0.5  +0.04  +0.05  0.49  -0.12  -0.07  -0.03  +0.48
 1.0  +0.28  +0.11  0.49  -0.09  +0.05  +0.23  +0.33
 1.5  +0.63  +0.04  0.49  +0.17  +0.10  +0.23  +1.05
 2.0  +0.89  +0.03  0.50  +0.12  +0.11  +0.09  +0.75
 2.5  +1.20  +0.04  0.50  +0.05  +0.05  -0.02  +0.98
 3.0  +1.62  +0.02  0.50  -0.00  +0.03  -0.15  +1.07
 3.5  +2.08  -0.01  0.50  -0.08  -0.00  -0.19  +0.97
 4.0  +2.53  -0.08  0.50  -0.02  +0.04  -0.14  +0.90
 4.5  +2.96  -0.17  0.50  +0.04  +0.06  -0.20  +1.11
 5.0  +3.39  -0.21  0.50  -0.04  +0.01  -0.24  +0.99
 5.5  +3.85  -0.29  0.50  -0.06  +0.01  -0.25  +0.96
 6.0  +4.30  -0.40  0.50  -0.02  +0.04  -0.25  +1.01
 6.5  +4.75  -0.49  0.50  -0.02  +0.03  -0.28  +1.04
 7.0  +5.21  -0.59  0.50  -0.05  +0.02  -0.31  +1.05
 7.5  +5.65  -0.70  0.50  -0.05  +0.03  -0.29  +0.89
 8.0  +6.09  -0.83  0.50  +0.00  +0.04  -0.31  +1.07
 8.5  +6.53  -0.94  0.50  -0.03  +0.02  -0.34  +1.01
 9.0  +6.98  -1.06  0.50  -0.06  +0.02  -0.35  +0.93
 9.5  +7.42  -1.21  0.50  -0.01  +0.04  -0.35  +0.99
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: ...##.#####..##...#....##...##...##..###...##...##...##...##...##...##..###...##...##...##...##...##
FR: .##...#...##...###..###..###..###...#...###..###..###..###..###..###..###..###..###..###..###..###..
BL: .##..##...###...#....##...##...##..###...##...##..###..###...##...##..###...##...##..###..###...##..
BR: ..###....#..#.#..#.#..#.#..###....#....#....#....#....#....#....#....#.........#....#....#....#....#
```

## Per-limb statistics
### FL
- foot contact duty: 0.51
- abd: actual min/mean/max = -0.17/-0.01/+0.06, target min/mean/max = -0.06/+0.00/+0.05, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.79/-0.44/+0.02, target min/mean/max = -0.78/-0.45/-0.12, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.93/+1.38, target min/mean/max = +0.53/+0.90/+1.39, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- controller errors: none
### FR
- foot contact duty: 0.46
- abd: actual min/mean/max = -0.12/-0.06/+0.11, target min/mean/max = -0.06/-0.06/-0.00, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.88/-0.50/+0.00, target min/mean/max = -0.85/-0.50/-0.06, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.01/+1.54, target min/mean/max = +0.13/+1.00/+1.53, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- controller errors: none
### BL
- foot contact duty: 0.44
- abd: actual min/mean/max = -0.03/+0.05/+0.11, target min/mean/max = +0.06/+0.06/+0.06, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.78/-0.49/+0.00, target min/mean/max = -0.73/-0.48/-0.10, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.06/+1.39, target min/mean/max = +0.28/+1.04/+1.38, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.35
- abd: actual min/mean/max = -0.14/-0.07/+0.05, target min/mean/max = -0.08/-0.08/-0.08, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.70/-0.38/+0.00, target min/mean/max = -0.69/-0.39/-0.06, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.79/+1.32, target min/mean/max = +0.30/+0.77/+1.29, mean |tracking error| = 0.11 rad, torque-saturated 1% of the time
- controller errors: none
