# Iteration 5 results

**SCORE (torso forward +x displacement after 10s): +8.044 m**

- final torso position: x=+8.044 y=-1.538 z=0.485 (started at x=0, y=0, z=0.56)
- final torso roll=-0.01 pitch=-0.01 yaw=-0.40 rad; upside down: False
- fraction of time torso (belly/back) was touching the ground: 0.00

## Score history (all iterations so far)
- iter 1: -0.138 m
- iter 2: +7.849 m
- iter 3: -0.552 m
- iter 4: +7.435 m
- iter 5: +8.044 m

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00
 0.5  +0.04  +0.05  0.49  -0.12  -0.07  -0.03  +0.49
 1.0  +0.28  +0.11  0.49  -0.08  +0.05  +0.26  +0.31
 1.5  +0.61  +0.05  0.49  +0.17  +0.12  +0.24  +1.01
 2.0  +0.84  +0.08  0.50  +0.07  +0.09  +0.09  +0.78
 2.5  +1.19  +0.15  0.50  -0.04  -0.01  +0.03  +1.02
 3.0  +1.65  +0.17  0.49  -0.04  +0.00  +0.06  +0.86
 3.5  +2.10  +0.15  0.48  +0.07  +0.03  -0.00  +1.13
 4.0  +2.51  +0.14  0.49  +0.03  +0.01  -0.11  +1.00
 4.5  +2.96  +0.09  0.49  +0.01  -0.01  -0.17  +1.05
 5.0  +3.44  +0.01  0.48  +0.00  -0.01  -0.21  +1.06
 5.5  +3.90  -0.10  0.48  +0.01  -0.01  -0.25  +1.05
 6.0  +4.37  -0.22  0.49  +0.00  -0.01  -0.29  +1.05
 6.5  +4.83  -0.36  0.49  -0.01  -0.01  -0.32  +1.03
 7.0  +5.30  -0.50  0.48  -0.01  -0.01  -0.33  +1.03
 7.5  +5.76  -0.66  0.49  -0.00  -0.01  -0.35  +1.03
 8.0  +6.22  -0.82  0.49  -0.01  -0.01  -0.37  +1.03
 8.5  +6.68  -1.00  0.49  -0.01  -0.01  -0.38  +1.03
 9.0  +7.13  -1.17  0.49  -0.01  -0.01  -0.39  +1.01
 9.5  +7.59  -1.36  0.49  -0.01  -0.01  -0.39  +1.02
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: ...##.#####..#....#....##..###...##...##...##...##...##...##...##...##...##...##...##...##...##...##
FR: .##...#...##...###..###...#...###..###..###..###..###..###..###..###..###..###..###..###..###..###..
BL: .##..##...###...#....##..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..
BR: ..###....#..#.#.##.#...##...##...##..###...##...##...##...##...##...##...##...##...##...##...##...##
```

## Per-limb statistics
### FL
- foot contact duty: 0.49
- abd: actual min/mean/max = -0.18/-0.01/+0.06, target min/mean/max = -0.07/-0.00/+0.05, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.77/-0.47/+0.03, target min/mean/max = -0.78/-0.47/-0.11, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.96/+1.38, target min/mean/max = +0.51/+0.94/+1.39, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- controller errors: none
### FR
- foot contact duty: 0.47
- abd: actual min/mean/max = -0.13/-0.06/+0.12, target min/mean/max = -0.06/-0.06/-0.00, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.88/-0.51/+0.00, target min/mean/max = -0.86/-0.50/-0.06, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.00/+1.54, target min/mean/max = +0.13/+0.99/+1.53, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- controller errors: none
### BL
- foot contact duty: 0.47
- abd: actual min/mean/max = -0.03/+0.05/+0.10, target min/mean/max = +0.06/+0.06/+0.06, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.79/-0.48/+0.00, target min/mean/max = -0.73/-0.48/-0.10, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.06/+1.39, target min/mean/max = +0.28/+1.04/+1.38, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.53
- abd: actual min/mean/max = -0.14/-0.08/+0.05, target min/mean/max = -0.08/-0.08/-0.08, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.73/-0.44/+0.00, target min/mean/max = -0.73/-0.45/-0.08, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.93/+1.32, target min/mean/max = +0.38/+0.91/+1.33, mean |tracking error| = 0.09 rad, torque-saturated 1% of the time
- controller errors: none
