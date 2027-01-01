# Iteration 2 results

**SCORE (torso forward +x displacement after 10s): +4.195 m**

- final torso position: x=+4.195 y=-0.074 z=0.469 (started at x=0, y=0, z=0.56)
- final torso roll=+0.09 pitch=-0.01 yaw=+1.82 rad; upside down: False
- fraction of time torso (belly/back) was touching the ground: 0.00

## Score history (all iterations so far)
- iter 1: +0.840 m
- iter 2: +4.195 m

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00
 0.5  +0.08  +0.04  0.46  -0.13  +0.07  +0.06  +0.46
 1.0  +0.34  -0.03  0.42  -0.34  +0.20  -0.04  +0.79
 1.5  +0.70  -0.23  0.42  +0.10  +0.14  -0.15  +0.65
 2.0  +0.86  -0.09  0.40  -0.19  +0.17  +0.15  +0.45
 2.5  +0.88  +0.09  0.44  -0.22  +0.09  -0.06  +0.42
 3.0  +1.03  +0.03  0.46  -0.25  +0.16  -0.07  +0.53
 3.5  +1.30  -0.23  0.45  -0.05  +0.08  -0.11  +0.79
 4.0  +1.61  -0.48  0.44  -0.00  +0.07  +0.01  +0.70
 4.5  +1.79  -0.53  0.44  +0.07  +0.09  +0.47  +0.55
 5.0  +1.95  -0.53  0.46  +0.10  +0.02  +0.69  +0.58
 5.5  +2.23  -0.34  0.46  -0.18  +0.13  +0.32  +1.05
 6.0  +2.76  -0.30  0.41  -0.43  +0.23  +0.05  +0.89
 6.5  +3.07  -0.47  0.43  -0.22  +0.19  +0.37  +0.17
 7.0  +3.07  -0.59  0.46  +0.04  +0.02  +0.79  +0.35
 7.5  +3.25  -0.47  0.48  -0.21  +0.17  +0.68  +0.96
 8.0  +3.76  -0.43  0.45  -0.12  +0.10  +0.54  +1.28
 8.5  +4.17  -0.43  0.40  -0.04  +0.13  +1.07  +0.67
 9.0  +4.13  -0.33  0.47  +0.25  +0.38  +1.66  +0.01
 9.5  +4.11  -0.30  0.45  -0.03  +0.06  +1.59  +0.02
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: .....#...##...#.....##...#...##...#....#....##.#...##.##...####.###.......##.........#....##........
FR: .##.#....#...###...##...#....#....#....#.##.#....#....#....#.#..##...#..#.#....########..######....#
BL: .####..###....#...........#..#...##...##....#....#...##...#..........#...##....#..............#...##
BR: .###.........##.....#....#........#.........#...##..#....#...........#...#...#.......#....#........#
```

## Per-limb statistics
### FL
- foot contact duty: 0.31
- abd: actual min/mean/max = -0.21/+0.10/+0.64, target min/mean/max = -0.08/+0.09/+0.52, mean |tracking error| = 0.11 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -1.09/-0.49/+0.33, target min/mean/max = -1.05/-0.53/+0.05, mean |tracking error| = 0.13 rad, torque-saturated 1% of the time
- knee: actual min/mean/max = +0.00/+1.06/+1.97, target min/mean/max = +0.13/+0.97/+1.77, mean |tracking error| = 0.22 rad, torque-saturated 10% of the time
- controller errors: none
### FR
- foot contact duty: 0.43
- abd: actual min/mean/max = -0.58/-0.15/+0.30, target min/mean/max = -0.44/-0.17/+0.08, mean |tracking error| = 0.13 rad, torque-saturated 1% of the time
- hip: actual min/mean/max = -0.86/-0.48/+0.09, target min/mean/max = -0.83/-0.53/-0.02, mean |tracking error| = 0.10 rad, torque-saturated 2% of the time
- knee: actual min/mean/max = +0.00/+1.15/+1.80, target min/mean/max = +0.04/+1.06/+1.47, mean |tracking error| = 0.17 rad, torque-saturated 7% of the time
- controller errors: none
### BL
- foot contact duty: 0.24
- abd: actual min/mean/max = -0.11/+0.09/+0.50, target min/mean/max = -0.05/+0.09/+0.45, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -1.06/-0.58/+0.00, target min/mean/max = -0.98/-0.55/+0.01, mean |tracking error| = 0.11 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.17/+1.69, target min/mean/max = +0.28/+1.16/+1.67, mean |tracking error| = 0.11 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.20
- abd: actual min/mean/max = -0.49/-0.15/+0.02, target min/mean/max = -0.14/-0.14/-0.14, mean |tracking error| = 0.05 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.89/-0.49/+0.00, target min/mean/max = -0.90/-0.50/-0.01, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.00/+1.61, target min/mean/max = +0.37/+1.00/+1.59, mean |tracking error| = 0.14 rad, torque-saturated 1% of the time
- controller errors: none
