# Iteration 8 results

**SCORE (torso forward +x displacement after 10s): -1.076 m**

- final torso position: x=-1.076 y=+0.180 z=0.547 (started at x=0, y=0, z=0.56)
- final torso roll=-0.87 pitch=+0.70 yaw=+1.12 rad; upside down: False
- fraction of time torso (belly/back) was touching the ground: 0.00

## Score history (all iterations so far)
- iter 1: +0.840 m
- iter 2: +4.195 m
- iter 3: +3.989 m
- iter 4: +3.745 m
- iter 5: +1.779 m
- iter 6: +1.402 m
- iter 7: -0.658 m
- iter 8: -1.076 m

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00
 0.5  +0.07  +0.01  0.47  -0.28  +0.17  +0.02  +0.66
 1.0  +0.34  -0.04  0.42  -0.01  +0.06  +0.38  +0.83
 1.5  +0.76  -0.03  0.42  -0.30  +0.11  -0.03  +1.40
 2.0  +1.22  -0.20  0.46  -0.24  +0.53  -0.12  +0.94
 2.5  +1.44  -0.14  0.46  -0.36  +0.49  -0.83  +0.75
 3.0  +1.52  -0.05  0.47  -0.05  -0.02  -1.32  +0.04
 3.5  +1.54  -0.10  0.46  -0.17  +0.07  -1.64  -0.02
 4.0  +1.54  -0.34  0.41  -0.05  +0.09  -1.74  +0.51
 4.5  +1.56  -0.65  0.50  -0.31  +0.06  -2.52  -0.20
 5.0  +1.34  -0.85  0.44  -0.36  +0.19  -2.81  -0.61
 5.5  +0.90  -1.04  0.42  -0.36  +0.22  -3.02  -0.79
 6.0  +0.59  -1.07  0.49  -0.37  +0.46  -2.99  -0.39
 6.5  +0.35  -0.95  0.45  -0.08  +0.05  +3.09  -0.95
 7.0  +0.03  -0.94  0.45  -0.20  +0.12  +2.92  -1.01
 7.5  -0.30  -0.84  0.44  -0.12  +0.18  +2.85  -0.91
 8.0  -0.55  -0.85  0.40  -0.35  +0.22  +2.12  -0.77
 8.5  -0.67  -0.85  0.45  -0.26  +0.18  +1.93  -0.07
 9.0  -0.72  -0.63  0.43  -0.35  +0.22  +2.07  -0.35
 9.5  -0.84  -0.14  0.42  -0.36  +0.28  +1.76  -0.47
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: ....##....#...##.#.##.#.###....#........#....##..##...####.##.........#...##.#.###...##..##...##.#..
FR: .##.#....#....#....#######...#....#....#.........#....#....##...##...#########.##....#...#.#..###...
BL: .##.#...##..#..............#..#...#....##.#..#.###....#..........#...#....#......####....#....#.....
BR: ...#.....#................#...#...#............#....#.........#..#.#...................#............
```

## Per-limb statistics
### FL
- foot contact duty: 0.42
- abd: actual min/mean/max = -0.25/+0.18/+0.63, target min/mean/max = -0.08/+0.20/+0.52, mean |tracking error| = 0.12 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -1.11/-0.47/+0.30, target min/mean/max = -1.07/-0.52/+0.13, mean |tracking error| = 0.14 rad, torque-saturated 2% of the time
- knee: actual min/mean/max = +0.00/+1.17/+2.01, target min/mean/max = +0.13/+1.10/+1.88, mean |tracking error| = 0.24 rad, torque-saturated 9% of the time
- controller errors: none
### FR
- foot contact duty: 0.39
- abd: actual min/mean/max = -0.53/-0.10/+0.25, target min/mean/max = -0.44/-0.11/+0.08, mean |tracking error| = 0.13 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.96/-0.47/+0.29, target min/mean/max = -0.91/-0.53/+0.19, mean |tracking error| = 0.12 rad, torque-saturated 1% of the time
- knee: actual min/mean/max = +0.00/+1.14/+1.75, target min/mean/max = +0.04/+1.06/+1.47, mean |tracking error| = 0.17 rad, torque-saturated 6% of the time
- controller errors: none
### BL
- foot contact duty: 0.26
- abd: actual min/mean/max = -0.22/+0.15/+0.51, target min/mean/max = -0.18/+0.16/+0.49, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.98/-0.55/+0.04, target min/mean/max = -0.89/-0.55/+0.09, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.17/+1.67, target min/mean/max = +0.39/+1.15/+1.67, mean |tracking error| = 0.11 rad, torque-saturated 1% of the time
- controller errors: none
### BR
- foot contact duty: 0.14
- abd: actual min/mean/max = -0.44/-0.22/+0.00, target min/mean/max = -0.32/-0.22/-0.17, mean |tracking error| = 0.05 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.89/-0.42/+0.21, target min/mean/max = -0.90/-0.42/+0.22, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.85/+1.63, target min/mean/max = +0.04/+0.85/+1.59, mean |tracking error| = 0.16 rad, torque-saturated 5% of the time
- controller errors: none
