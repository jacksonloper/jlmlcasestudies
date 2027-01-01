# Iteration 3 results

**SCORE (torso forward +x displacement after 10s): -0.552 m**

- final torso position: x=-0.552 y=+1.482 z=0.081 (started at x=0, y=0, z=0.56)
- final torso roll=+2.89 pitch=+0.00 yaw=+0.82 rad; upside down: True
- fraction of time torso (belly/back) was touching the ground: 0.02

## Score history (all iterations so far)
- iter 1: -0.138 m
- iter 2: +7.849 m
- iter 3: -0.552 m

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00
 0.5  +0.03  +0.08  0.49  -0.15  -0.10  -0.08  +0.42
 1.0  +0.13  +0.20  0.50  -0.27  -0.07  +0.22  -0.07
 1.5  +0.31  +0.21  0.52  -0.08  -0.02  +0.10  +0.85
 2.0  +0.69  +0.29  0.51  -0.08  +0.28  +0.28  +0.56
 2.5  +0.69  +0.20  0.51  -0.15  -0.04  +1.05  -0.06
 3.0  +0.75  +0.28  0.51  -0.19  -0.07  +0.83  +0.17
 3.5  +0.92  +0.56  0.52  -0.10  +0.31  +0.91  +0.38
 4.0  +0.91  +0.51  0.51  -0.29  -0.03  +1.69  -0.03
 4.5  +0.82  +0.55  0.50  -0.31  -0.18  +1.79  -0.67
 5.0  +0.61  +0.54  0.50  -0.38  -0.14  +1.57  -0.32
 5.5  +0.53  +0.51  0.51  -0.50  -0.31  +1.35  -0.29
 6.0  +0.37  +0.51  0.49  -0.31  -0.11  +1.02  -0.41
 6.5  +0.13  +0.30  0.50  -0.24  -0.19  +0.75  -0.58
 7.0  +0.04  +0.46  0.50  -0.29  -0.15  +0.91  -0.09
 7.5  -0.06  +0.57  0.50  -0.30  -0.11  +0.96  -0.42
 8.0  -0.09  +0.60  0.50  -0.26  -0.13  +0.67  +0.04
 8.5  -0.00  +0.84  0.53  -0.42  -0.01  +0.85  +0.01
 9.0  -0.02  +1.01  0.54  -0.55  +0.06  +0.93  -0.24
 9.5  -0.39  +1.32  0.25  -1.65  -0.03  +0.81  -1.05
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: ...##.####..###.#########...#..#########....#.####..#...####.##.#..#.#.####..#...#############......
FR: .##...#.........#....##........#...##.........................#.....................................
BL: .##..###..##...##.....#..##...##........###..#....#####....##....###..#....###..###..###...#........
BR: ..###.......#.##............##........#...#.#..#..............###....#..#....#.#....................
```

## Per-limb statistics
### FL
- foot contact duty: 0.60
- abd: actual min/mean/max = -0.36/+0.01/+0.31, target min/mean/max = -0.20/+0.07/+0.20, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.84/-0.26/+0.38, target min/mean/max = -0.80/-0.35/+0.24, mean |tracking error| = 0.15 rad, torque-saturated 3% of the time
- knee: actual min/mean/max = +0.00/+0.81/+1.33, target min/mean/max = +0.04/+0.71/+1.32, mean |tracking error| = 0.19 rad, torque-saturated 8% of the time
- controller errors: none
### FR
- foot contact duty: 0.13
- abd: actual min/mean/max = -0.16/-0.05/+0.10, target min/mean/max = -0.06/-0.06/-0.00, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.90/-0.49/+0.00, target min/mean/max = -0.88/-0.49/-0.06, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.98/+1.53, target min/mean/max = +0.13/+0.98/+1.53, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- controller errors: none
### BL
- foot contact duty: 0.39
- abd: actual min/mean/max = -0.22/+0.03/+0.19, target min/mean/max = +0.06/+0.06/+0.06, mean |tracking error| = 0.05 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.88/-0.54/+0.00, target min/mean/max = -0.80/-0.47/-0.10, mean |tracking error| = 0.15 rad, torque-saturated 6% of the time
- knee: actual min/mean/max = +0.00/+1.03/+1.57, target min/mean/max = +0.28/+1.04/+1.44, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.20
- abd: actual min/mean/max = -0.19/-0.07/+0.06, target min/mean/max = -0.08/-0.08/-0.08, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.72/-0.26/+0.04, target min/mean/max = -0.69/-0.26/+0.06, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.51/+1.22, target min/mean/max = +0.28/+0.51/+1.19, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- controller errors: none
