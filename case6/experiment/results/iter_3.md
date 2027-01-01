# Iteration 3 results

**SCORE (torso forward +x displacement after 10s): +3.989 m**

- final torso position: x=+3.989 y=+5.751 z=0.455 (started at x=0, y=0, z=0.56)
- final torso roll=+0.12 pitch=+0.04 yaw=+2.07 rad; upside down: False
- fraction of time torso (belly/back) was touching the ground: 0.00

## Score history (all iterations so far)
- iter 1: +0.840 m
- iter 2: +4.195 m
- iter 3: +3.989 m

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00
 0.5  +0.09  +0.04  0.47  -0.17  +0.09  +0.08  +0.47
 1.0  +0.33  -0.05  0.47  -0.11  +0.08  +0.19  +0.94
 1.5  +0.70  -0.11  0.44  +0.33  +0.05  +0.81  +0.65
 2.0  +0.90  +0.13  0.47  +0.04  +0.04  +1.25  +0.52
 2.5  +1.18  +0.60  0.47  -0.12  +0.11  +1.12  +0.94
 3.0  +1.60  +1.04  0.44  +0.19  +0.05  +1.42  +0.25
 3.5  +1.66  +1.33  0.49  -0.06  +0.06  +0.81  +0.59
 4.0  +1.96  +1.65  0.46  +0.14  +0.03  +1.21  +0.57
 4.5  +2.11  +2.14  0.44  +0.11  +0.09  +1.06  +0.29
 5.0  +2.28  +2.47  0.45  -0.02  +0.06  +1.07  +0.80
 5.5  +2.58  +2.88  0.42  +0.22  +0.11  +1.17  +0.49
 6.0  +2.80  +3.05  0.45  -0.04  +0.27  +1.18  +0.45
 6.5  +3.02  +3.20  0.47  +0.16  -0.01  +1.26  +0.38
 7.0  +3.18  +3.55  0.47  +0.05  +0.03  +1.05  +0.44
 7.5  +3.38  +4.03  0.45  +0.07  +0.08  +0.99  +0.53
 8.0  +3.58  +4.42  0.47  -0.14  +0.14  +0.93  +0.81
 8.5  +3.87  +4.82  0.44  +0.14  +0.11  +1.33  +0.17
 9.0  +4.03  +5.11  0.45  -0.04  +0.16  +1.69  +0.10
 9.5  +4.12  +5.45  0.47  +0.14  -0.01  +1.90  -0.46
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: ....##...#............#.......##.............#.........#...###....#...#.#..#...#.....#....#.........
FR: .##.#....#....##...#....#...###.#.#....##..##....#...##.........#..###....#....#..###.........#....#
BL: .####..###...#.....#...##....#...##...##....#....#....#.........#...##..#.#....#....#..#..#..##..##.
BR: .###..........#....#.......#.#.........#..#.#.........#.....#...#.......#....#....#.......#...#....#
```

## Per-limb statistics
### FL
- foot contact duty: 0.24
- abd: actual min/mean/max = -0.27/+0.10/+0.63, target min/mean/max = -0.18/+0.11/+0.60, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -1.12/-0.51/+0.16, target min/mean/max = -1.10/-0.53/+0.16, mean |tracking error| = 0.13 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.98/+1.81, target min/mean/max = +0.13/+0.93/+1.76, mean |tracking error| = 0.19 rad, torque-saturated 7% of the time
- controller errors: none
### FR
- foot contact duty: 0.37
- abd: actual min/mean/max = -0.64/-0.13/+0.24, target min/mean/max = -0.50/-0.14/+0.12, mean |tracking error| = 0.12 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.84/-0.45/+0.19, target min/mean/max = -0.77/-0.48/-0.02, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.07/+1.77, target min/mean/max = +0.04/+0.98/+1.41, mean |tracking error| = 0.19 rad, torque-saturated 9% of the time
- controller errors: none
### BL
- foot contact duty: 0.31
- abd: actual min/mean/max = -0.15/+0.11/+0.56, target min/mean/max = -0.05/+0.11/+0.45, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -1.12/-0.53/+0.14, target min/mean/max = -1.04/-0.50/+0.16, mean |tracking error| = 0.15 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.95/+1.58, target min/mean/max = +0.28/+0.94/+1.52, mean |tracking error| = 0.15 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.22
- abd: actual min/mean/max = -0.43/-0.14/+0.05, target min/mean/max = -0.24/-0.14/-0.05, mean |tracking error| = 0.05 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.84/-0.40/+0.00, target min/mean/max = -0.84/-0.43/-0.03, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.87/+1.60, target min/mean/max = +0.38/+0.85/+1.59, mean |tracking error| = 0.14 rad, torque-saturated 4% of the time
- controller errors: none
