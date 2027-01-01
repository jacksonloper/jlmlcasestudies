# Iteration 18 results

**SCORE (torso +x when the ball left the dish, or at 10s if it never did): +4.335 m**

- BALL: stayed in the dish for the whole run. Furthest from the centre 0.075 m (the rim is at 0.09).
- final torso position: x=+4.335 y=-0.501 z=0.485 (started at x=0, y=0, z=0.56)
- final torso roll=+0.01 pitch=+0.01 yaw=-0.15 rad; upside down: False
- fraction of time torso (belly/back) was touching the ground: 0.00

## Score history (all iterations so far) -- iterations 1-10 carried nothing, 11-13 a pole
- iter 1: -0.138 m
- iter 2: +7.849 m
- iter 3: -0.552 m
- iter 4: +7.435 m
- iter 5: +8.044 m
- iter 6: +8.345 m
- iter 7: +7.869 m
- iter 8: +8.345 m
- iter 9: +8.345 m
- iter 10: +8.345 m
- iter 11: +7.712 m
- iter 12: +8.119 m
- iter 13: +7.164 m
- iter 14: +0.069 m
- iter 15: +4.335 m
- iter 16: +4.335 m
- iter 17: +4.335 m
- iter 18: +4.335 m

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00
 0.5  +0.00  +0.00  0.53  -0.00  -0.00  +0.00  +0.02
 1.0  +0.02  +0.01  0.52  +0.01  -0.01  -0.02  +0.07
 1.5  +0.07  -0.00  0.51  +0.01  -0.02  +0.00  +0.24
 2.0  +0.18  -0.01  0.50  +0.03  -0.00  +0.04  +0.27
 2.5  +0.32  +0.00  0.49  +0.02  -0.01  -0.02  +0.36
 3.0  +0.51  +0.01  0.49  +0.01  -0.01  -0.07  +0.43
 3.5  +0.74  -0.01  0.49  +0.01  -0.00  -0.14  +0.54
 4.0  +1.00  -0.03  0.49  -0.02  -0.01  -0.18  +0.59
 4.5  +1.28  -0.07  0.49  -0.03  -0.01  -0.17  +0.56
 5.0  +1.56  -0.11  0.49  -0.01  -0.00  -0.17  +0.60
 5.5  +1.83  -0.15  0.49  -0.01  -0.01  -0.18  +0.60
 6.0  +2.11  -0.19  0.49  -0.02  -0.01  -0.18  +0.58
 6.5  +2.39  -0.22  0.49  -0.02  -0.01  -0.17  +0.57
 7.0  +2.67  -0.26  0.49  -0.01  -0.00  -0.17  +0.60
 7.5  +2.95  -0.30  0.49  -0.02  -0.01  -0.19  +0.60
 8.0  +3.23  -0.34  0.48  -0.03  -0.01  -0.17  +0.54
 8.5  +3.51  -0.38  0.49  +0.00  +0.00  -0.16  +0.61
 9.0  +3.77  -0.42  0.49  -0.02  -0.01  -0.20  +0.61
 9.5  +4.05  -0.45  0.48  -0.05  -0.02  -0.18  +0.52
```

## Ball position in the dish (every 0.2 s; metres from the centre, torso frame; rim at 0.09)
```
   t  forward     left  distance
 0.0   +0.000   +0.000     0.000
 0.2   +0.001   -0.006     0.006
 0.4   -0.005   +0.005     0.007
 0.6   -0.007   +0.021     0.022
 0.8   -0.011   +0.011     0.015
 1.0   -0.012   -0.027     0.030
 1.2   -0.012   -0.016     0.020
 1.4   -0.016   -0.013     0.021
 1.6   -0.030   -0.020     0.036
 1.8   -0.036   -0.006     0.036
 2.0   -0.009   +0.011     0.014
 2.2   +0.014   +0.007     0.016
 2.4   +0.003   -0.024     0.024
 2.6   -0.006   -0.053     0.053
 2.8   -0.045   -0.035     0.057
 3.0   -0.049   +0.002     0.049
 3.2   -0.023   +0.040     0.046
 3.4   -0.016   +0.047     0.050
 3.6   +0.017   +0.014     0.022
 3.8   +0.010   -0.020     0.022
 4.0   -0.000   -0.041     0.041
 4.2   -0.015   -0.025     0.030
 4.4   -0.037   +0.022     0.043
 4.6   -0.016   +0.057     0.060
 4.8   -0.007   +0.065     0.066
 5.0   +0.010   +0.028     0.030
 5.2   +0.028   -0.023     0.037
 5.4   +0.003   -0.053     0.053
 5.6   -0.011   -0.048     0.049
 5.8   -0.040   +0.007     0.041
 6.0   -0.030   +0.058     0.065
 6.2   +0.003   +0.075     0.075
 6.4   +0.011   +0.046     0.048
 6.6   +0.030   -0.011     0.032
 6.8   -0.000   -0.047     0.047
 7.0   -0.023   -0.047     0.053
 7.2   -0.023   -0.010     0.025
 7.4   -0.027   +0.036     0.045
 7.6   -0.003   +0.054     0.054
 7.8   +0.000   +0.047     0.047
 8.0   +0.019   +0.015     0.024
 8.2   +0.023   -0.012     0.026
 8.4   -0.019   -0.018     0.026
 8.6   -0.025   -0.015     0.029
 8.8   -0.029   +0.003     0.029
 9.0   -0.010   +0.008     0.013
 9.2   +0.009   +0.014     0.016
 9.4   +0.010   +0.025     0.027
 9.6   +0.023   +0.031     0.039
 9.8   -0.012   +0.037     0.039
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: .#####..###..###.####..###..##...##...##...##...##...##...##...##...##...##...##...##...##...###..##
FR: .########.###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..
BL: .############..###...##..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..
BR: .#####.###..###...###.####.###..###...##...##...##...##...##...##...##...##...##...##...##...##...##
```

## Per-limb statistics
### FL
- foot contact duty: 0.57
- abd: actual min/mean/max = -0.03/-0.00/+0.04, target min/mean/max = -0.02/+0.00/+0.02, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.70/-0.42/+0.00, target min/mean/max = -0.69/-0.43/-0.14, mean |tracking error| = 0.04 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.88/+1.31, target min/mean/max = +0.27/+0.85/+1.31, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- controller errors: none
### FR
- foot contact duty: 0.56
- abd: actual min/mean/max = -0.10/-0.06/+0.02, target min/mean/max = -0.06/-0.05/-0.00, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.72/-0.44/+0.00, target min/mean/max = -0.71/-0.44/-0.06, mean |tracking error| = 0.05 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.89/+1.35, target min/mean/max = +0.13/+0.88/+1.35, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- controller errors: none
### BL
- foot contact duty: 0.54
- abd: actual min/mean/max = +0.00/+0.06/+0.11, target min/mean/max = +0.06/+0.06/+0.06, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.68/-0.43/+0.00, target min/mean/max = -0.67/-0.43/-0.10, mean |tracking error| = 0.04 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.98/+1.38, target min/mean/max = +0.28/+0.96/+1.38, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.60
- abd: actual min/mean/max = -0.12/-0.09/+0.00, target min/mean/max = -0.08/-0.08/-0.08, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.68/-0.43/+0.00, target min/mean/max = -0.68/-0.44/-0.02, mean |tracking error| = 0.04 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.90/+1.30, target min/mean/max = +0.04/+0.88/+1.31, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- controller errors: none
