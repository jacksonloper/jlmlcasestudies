# Iteration 4 results

**SCORE (torso forward +x displacement after 10s): +7.435 m**

- final torso position: x=+7.435 y=-2.391 z=0.485 (started at x=0, y=0, z=0.56)
- final torso roll=+0.01 pitch=-0.01 yaw=-0.71 rad; upside down: False
- fraction of time torso (belly/back) was touching the ground: 0.00

## Score history (all iterations so far)
- iter 1: -0.138 m
- iter 2: +7.849 m
- iter 3: -0.552 m
- iter 4: +7.435 m

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00
 0.5  +0.04  +0.05  0.49  -0.12  -0.07  -0.03  +0.48
 1.0  +0.28  +0.11  0.49  -0.08  +0.05  +0.23  +0.32
 1.5  +0.62  +0.04  0.49  +0.18  +0.11  +0.22  +1.00
 2.0  +0.84  +0.04  0.50  +0.08  +0.10  +0.05  +0.72
 2.5  +1.18  +0.08  0.50  +0.01  +0.02  -0.01  +1.07
 3.0  +1.64  +0.09  0.49  -0.04  -0.02  -0.05  +0.94
 3.5  +2.11  +0.04  0.48  +0.04  +0.01  -0.05  +1.04
 4.0  +2.51  -0.02  0.48  +0.08  +0.03  -0.19  +0.98
 4.5  +2.90  -0.11  0.49  +0.05  +0.02  -0.27  +1.02
 5.0  +3.32  -0.22  0.49  -0.00  -0.01  -0.33  +1.01
 5.5  +3.77  -0.36  0.48  -0.02  -0.02  -0.34  +0.97
 6.0  +4.22  -0.53  0.48  +0.01  -0.00  -0.35  +1.01
 6.5  +4.65  -0.69  0.49  +0.01  -0.00  -0.42  +0.99
 7.0  +5.07  -0.88  0.49  -0.01  -0.01  -0.46  +0.95
 7.5  +5.50  -1.09  0.48  +0.00  -0.01  -0.49  +0.93
 8.0  +5.91  -1.32  0.48  +0.01  -0.00  -0.54  +0.93
 8.5  +6.30  -1.56  0.49  +0.01  -0.01  -0.59  +0.90
 9.0  +6.69  -1.82  0.49  +0.00  -0.01  -0.63  +0.87
 9.5  +7.07  -2.10  0.48  +0.00  -0.01  -0.67  +0.85
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: ...##.#####..##...#....##...##...##...##...##...##...##...##...##...##...##...##...##...##...##...##
FR: .##...#...##...###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..
BL: .##..##...###...#....##..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..
BR: ..###....#..#.#.##.#...##...##...##..###..###...##...##...##...##...##...##...##...##...##...##...##
```

## Per-limb statistics
### FL
- foot contact duty: 0.48
- abd: actual min/mean/max = -0.17/-0.01/+0.07, target min/mean/max = -0.07/-0.00/+0.05, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.77/-0.47/+0.02, target min/mean/max = -0.78/-0.47/-0.12, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.96/+1.38, target min/mean/max = +0.53/+0.94/+1.39, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- controller errors: none
### FR
- foot contact duty: 0.49
- abd: actual min/mean/max = -0.13/-0.06/+0.12, target min/mean/max = -0.06/-0.06/-0.00, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.88/-0.50/+0.00, target min/mean/max = -0.85/-0.50/-0.06, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.01/+1.54, target min/mean/max = +0.13/+1.00/+1.53, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- controller errors: none
### BL
- foot contact duty: 0.46
- abd: actual min/mean/max = -0.03/+0.05/+0.10, target min/mean/max = +0.06/+0.06/+0.06, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.78/-0.49/+0.00, target min/mean/max = -0.73/-0.48/-0.10, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.06/+1.39, target min/mean/max = +0.28/+1.04/+1.38, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.54
- abd: actual min/mean/max = -0.14/-0.08/+0.04, target min/mean/max = -0.08/-0.08/-0.08, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.72/-0.44/+0.00, target min/mean/max = -0.72/-0.46/-0.09, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.94/+1.33, target min/mean/max = +0.38/+0.91/+1.33, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- controller errors: none
