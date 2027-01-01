# Iteration 1 results

**SCORE (torso forward +x displacement after 10s): -0.138 m**

- final torso position: x=-0.138 y=-0.296 z=0.495 (started at x=0, y=0, z=0.56)
- final torso roll=+0.05 pitch=-0.05 yaw=-0.21 rad; upside down: False
- fraction of time torso (belly/back) was touching the ground: 0.00

## Score history (all iterations so far)
- iter 1: -0.138 m

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00
 0.5  -0.03  +0.07  0.49  -0.15  -0.12  -0.03  +0.15
 1.0  +0.13  +0.04  0.48  -0.04  -0.04  +0.33  +0.29
 1.5  +0.12  -0.10  0.50  +0.04  -0.04  +0.43  -0.27
 2.0  +0.09  -0.15  0.50  +0.10  -0.04  +0.37  -0.27
 2.5  +0.06  -0.16  0.49  +0.02  -0.05  +0.37  -0.18
 3.0  +0.06  -0.16  0.50  +0.04  -0.04  +0.40  -0.22
 3.5  +0.04  -0.18  0.50  +0.07  -0.05  +0.35  -0.23
 4.0  +0.02  -0.19  0.49  +0.04  -0.05  +0.34  -0.20
 4.5  +0.01  -0.20  0.50  +0.07  -0.04  +0.30  -0.23
 5.0  -0.01  -0.21  0.50  +0.06  -0.05  +0.26  -0.21
 5.5  -0.03  -0.22  0.50  +0.06  -0.05  +0.23  -0.20
 6.0  -0.04  -0.23  0.50  +0.06  -0.05  +0.18  -0.20
 6.5  -0.06  -0.24  0.50  +0.06  -0.05  +0.14  -0.19
 7.0  -0.07  -0.25  0.50  +0.06  -0.04  +0.11  -0.21
 7.5  -0.09  -0.26  0.50  +0.06  -0.04  +0.07  -0.18
 8.0  -0.10  -0.27  0.50  +0.06  -0.05  +0.02  -0.16
 8.5  -0.11  -0.28  0.50  +0.06  -0.05  -0.04  -0.15
 9.0  -0.12  -0.29  0.50  +0.05  -0.05  -0.10  -0.15
 9.5  -0.13  -0.29  0.50  +0.05  -0.05  -0.16  -0.14
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: ..###.####.##...##...##...###..##...###..##...###..###..##...###..##...##...##...##...##...##...##..
FR: .###.......##.#.####.####.####.####.####.####.####.####.####.####.####.####.####.####.####.####.####
BL: .##..###...#...##....#...###..##....#...##...##...##...##...##...##...##...##...##...##...##...##...
BR: ..###....#..#..#....#....#....#....#....#....#....#....#....#....#....#....#....#....#....#....#....
```

## Per-limb statistics
### FL
- foot contact duty: 0.42
- abd: actual min/mean/max = -0.08/-0.01/+0.06, target min/mean/max = -0.04/-0.02/+0.05, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.62/-0.38/+0.00, target min/mean/max = -0.67/-0.43/-0.18, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.89/+1.30, target min/mean/max = +0.56/+0.85/+1.25, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- controller errors: none
### FR
- foot contact duty: 0.75
- abd: actual min/mean/max = -0.11/-0.04/+0.05, target min/mean/max = -0.06/-0.06/-0.00, mean |tracking error| = 0.04 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.74/-0.40/+0.00, target min/mean/max = -0.76/-0.47/-0.06, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.01/+1.53, target min/mean/max = +0.13/+0.93/+1.35, mean |tracking error| = 0.14 rad, torque-saturated 0% of the time
- controller errors: none
### BL
- foot contact duty: 0.39
- abd: actual min/mean/max = -0.14/+0.02/+0.13, target min/mean/max = +0.06/+0.06/+0.06, mean |tracking error| = 0.05 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.85/-0.62/+0.00, target min/mean/max = -0.81/-0.54/-0.10, mean |tracking error| = 0.16 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.16/+1.55, target min/mean/max = +0.28/+1.18/+1.53, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.27
- abd: actual min/mean/max = -0.13/-0.06/+0.07, target min/mean/max = -0.08/-0.08/-0.08, mean |tracking error| = 0.03 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.71/-0.51/+0.00, target min/mean/max = -0.72/-0.52/-0.30, mean |tracking error| = 0.04 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.04/+1.41, target min/mean/max = +0.86/+1.03/+1.35, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- controller errors: none
