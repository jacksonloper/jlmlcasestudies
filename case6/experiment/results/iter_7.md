# Iteration 7 results

**SCORE (torso forward +x displacement after 10s): -0.658 m**

- final torso position: x=-0.658 y=-3.074 z=0.438 (started at x=0, y=0, z=0.56)
- final torso roll=-0.09 pitch=+0.36 yaw=-2.52 rad; upside down: False
- fraction of time torso (belly/back) was touching the ground: 0.00

## Score history (all iterations so far)
- iter 1: +0.840 m
- iter 2: +4.195 m
- iter 3: +3.989 m
- iter 4: +3.745 m
- iter 5: +1.779 m
- iter 6: +1.402 m
- iter 7: -0.658 m

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00
 0.5  +0.08  +0.03  0.46  -0.18  +0.12  +0.07  +0.60
 1.0  +0.31  -0.03  0.44  -0.24  +0.13  +0.17  +0.99
 1.5  +0.81  -0.10  0.41  -0.32  +0.28  -0.25  +1.03
 2.0  +1.14  +0.03  0.43  -0.70  +0.28  -1.00  +0.23
 2.5  +1.20  -0.03  0.50  -0.50  +0.63  -0.92  +0.13
 3.0  +1.08  -0.08  0.46  -0.02  +0.03  -0.96  -0.19
 3.5  +1.07  -0.21  0.48  +0.04  +0.02  -1.02  +0.07
 4.0  +1.19  -0.42  0.44  -0.24  +0.18  -1.08  +0.37
 4.5  +1.31  -0.80  0.42  -0.39  +0.27  -1.48  +0.39
 5.0  +1.46  -1.08  0.40  -0.41  +0.24  -1.80  +0.14
 5.5  +1.28  -1.15  0.44  -0.11  +0.09  -1.71  -0.20
 6.0  +1.20  -1.35  0.43  -0.26  +0.15  -1.87  -0.17
 6.5  +1.10  -1.79  0.41  -0.43  +0.29  -2.16  -0.01
 7.0  +1.06  -2.08  0.40  -0.49  +0.26  -2.65  -0.41
 7.5  +0.75  -2.05  0.44  -0.17  +0.11  -2.56  -0.79
 8.0  +0.48  -2.21  0.43  -0.37  +0.19  -2.38  -0.93
 8.5  +0.19  -2.50  0.39  -0.03  +0.15  -2.33  -0.34
 9.0  +0.08  -2.78  0.46  -0.04  +0.03  -2.61  -0.74
 9.5  -0.34  -2.97  0.42  -0.42  +0.27  -2.85  -0.81
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: ..#..##...#...##.#.####..###........###...#.##.#.###........#.######.####...#..##.........#..######.
FR: .##.#....#....###........##..#..#..#...#....###...#...#....##...##....#...##...###..##........#...##
BL: .##.#...##....#.....##.......#.....#...#....#.....#......###....#....##........#....#...###..##.....
BR: .#.#........#................##.#..##.....#...........#..#....#.........#................#..........
```

## Per-limb statistics
### FL
- foot contact duty: 0.48
- abd: actual min/mean/max = -0.19/+0.18/+0.63, target min/mean/max = -0.08/+0.20/+0.52, mean |tracking error| = 0.11 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -1.05/-0.50/+0.19, target min/mean/max = -1.05/-0.56/-0.06, mean |tracking error| = 0.12 rad, torque-saturated 1% of the time
- knee: actual min/mean/max = +0.00/+1.25/+2.10, target min/mean/max = +0.13/+1.17/+1.88, mean |tracking error| = 0.21 rad, torque-saturated 7% of the time
- controller errors: none
### FR
- foot contact duty: 0.37
- abd: actual min/mean/max = -0.51/-0.09/+0.27, target min/mean/max = -0.44/-0.10/+0.08, mean |tracking error| = 0.12 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.91/-0.48/+0.32, target min/mean/max = -0.93/-0.53/+0.27, mean |tracking error| = 0.11 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.15/+1.73, target min/mean/max = +0.04/+1.07/+1.47, mean |tracking error| = 0.17 rad, torque-saturated 8% of the time
- controller errors: none
### BL
- foot contact duty: 0.28
- abd: actual min/mean/max = -0.11/+0.16/+0.49, target min/mean/max = -0.05/+0.18/+0.45, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.91/-0.57/+0.00, target min/mean/max = -0.87/-0.56/-0.18, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.18/+1.68, target min/mean/max = +0.38/+1.16/+1.67, mean |tracking error| = 0.11 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.16
- abd: actual min/mean/max = -0.40/-0.21/+0.01, target min/mean/max = -0.32/-0.21/-0.17, mean |tracking error| = 0.05 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.96/-0.50/+0.14, target min/mean/max = -0.92/-0.51/+0.22, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.02/+1.57, target min/mean/max = +0.05/+1.03/+1.53, mean |tracking error| = 0.12 rad, torque-saturated 1% of the time
- controller errors: none
