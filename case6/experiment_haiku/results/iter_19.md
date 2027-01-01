# Iteration 19 results

**SCORE (torso +x when the ball left the dish, or at 10s if it never did): +4.742 m**

- BALL: stayed in the dish for the whole run. Furthest from the centre 0.081 m (the rim is at 0.09).
- final torso position: x=+4.742 y=-0.412 z=0.485 (started at x=0, y=0, z=0.56)
- final torso roll=+0.01 pitch=+0.01 yaw=-0.10 rad; upside down: False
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
- iter 19: +4.742 m

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00
 0.5  +0.00  +0.00  0.53  -0.00  -0.00  +0.00  +0.02
 1.0  +0.02  +0.01  0.52  +0.01  -0.01  -0.02  +0.07
 1.5  +0.07  -0.00  0.51  +0.01  -0.02  -0.00  +0.26
 2.0  +0.18  -0.01  0.50  +0.04  +0.00  +0.05  +0.29
 2.5  +0.33  -0.01  0.50  +0.03  -0.00  +0.00  +0.41
 3.0  +0.53  +0.00  0.49  +0.01  -0.01  -0.06  +0.48
 3.5  +0.79  -0.01  0.49  +0.02  +0.00  -0.12  +0.61
 4.0  +1.07  -0.04  0.49  -0.01  -0.00  -0.16  +0.67
 4.5  +1.38  -0.07  0.49  -0.02  -0.01  -0.16  +0.65
 5.0  +1.69  -0.11  0.49  -0.01  +0.00  -0.14  +0.67
 5.5  +1.99  -0.14  0.49  -0.01  +0.00  -0.14  +0.69
 6.0  +2.30  -0.17  0.49  -0.02  -0.00  -0.15  +0.66
 6.5  +2.60  -0.20  0.49  -0.02  -0.00  -0.13  +0.65
 7.0  +2.91  -0.24  0.49  -0.00  +0.00  -0.13  +0.68
 7.5  +3.21  -0.27  0.49  -0.01  -0.00  -0.15  +0.68
 8.0  +3.52  -0.29  0.49  -0.03  -0.01  -0.13  +0.63
 8.5  +3.83  -0.33  0.49  +0.00  +0.01  -0.11  +0.68
 9.0  +4.12  -0.35  0.49  -0.01  -0.00  -0.14  +0.69
 9.5  +4.43  -0.37  0.49  -0.03  -0.01  -0.12  +0.61
```

## Ball position in the dish (every 0.2 s; metres from the centre, torso frame; rim at 0.09)
```
   t  forward     left  distance
 0.0   +0.000   +0.000     0.000
 0.2   +0.001   -0.006     0.006
 0.4   -0.004   +0.005     0.007
 0.6   -0.008   +0.020     0.022
 0.8   -0.011   +0.011     0.016
 1.0   -0.012   -0.028     0.030
 1.2   -0.012   -0.015     0.020
 1.4   -0.017   -0.012     0.021
 1.6   -0.033   -0.019     0.038
 1.8   -0.036   -0.003     0.037
 2.0   -0.006   +0.016     0.017
 2.2   +0.019   +0.003     0.020
 2.4   +0.004   -0.031     0.031
 2.6   -0.013   -0.062     0.064
 2.8   -0.052   -0.044     0.068
 3.0   -0.050   -0.004     0.051
 3.2   -0.023   +0.042     0.048
 3.4   -0.017   +0.059     0.061
 3.6   +0.019   +0.027     0.032
 3.8   +0.015   -0.020     0.024
 4.0   +0.003   -0.055     0.055
 4.2   -0.015   -0.047     0.049
 4.4   -0.041   +0.007     0.042
 4.6   -0.021   +0.058     0.062
 4.8   -0.009   +0.079     0.080
 5.0   +0.015   +0.047     0.049
 5.2   +0.038   -0.016     0.041
 5.4   +0.007   -0.059     0.059
 5.6   -0.014   -0.065     0.067
 5.8   -0.045   -0.012     0.046
 6.0   -0.034   +0.050     0.061
 6.2   +0.002   +0.080     0.080
 6.4   +0.015   +0.061     0.063
 6.6   +0.036   +0.002     0.036
 6.8   +0.004   -0.045     0.045
 7.0   -0.024   -0.057     0.062
 7.2   -0.024   -0.027     0.036
 7.4   -0.028   +0.026     0.038
 7.6   -0.003   +0.054     0.054
 7.8   +0.003   +0.054     0.054
 8.0   +0.019   +0.021     0.029
 8.2   +0.021   -0.014     0.026
 8.4   -0.019   -0.026     0.032
 8.6   -0.023   -0.023     0.032
 8.8   -0.025   +0.001     0.025
 9.0   -0.009   +0.017     0.019
 9.2   +0.011   +0.021     0.024
 9.4   +0.009   +0.024     0.026
 9.6   +0.020   +0.017     0.026
 9.8   -0.016   +0.018     0.024
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: .#####..###..###.###...###..###..##...##...##...##...##...##...##...##...##...##...##...##...##...##
FR: .########.###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..
BL: .############..###...##...##..###..###..###..###..###..###..###..###..###..###..###..###..###..###..
BR: .#####.###..###...###.####.###..###...##...##...##...##...##...##...##...##...##...##...##...##...##
```

## Per-limb statistics
### FL
- foot contact duty: 0.58
- abd: actual min/mean/max = -0.03/-0.00/+0.04, target min/mean/max = -0.02/+0.00/+0.01, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.66/-0.41/+0.00, target min/mean/max = -0.66/-0.42/-0.14, mean |tracking error| = 0.04 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.86/+1.23, target min/mean/max = +0.27/+0.83/+1.24, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- controller errors: none
### FR
- foot contact duty: 0.57
- abd: actual min/mean/max = -0.10/-0.06/+0.02, target min/mean/max = -0.06/-0.05/-0.00, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.70/-0.43/+0.00, target min/mean/max = -0.69/-0.43/-0.06, mean |tracking error| = 0.05 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.87/+1.28, target min/mean/max = +0.13/+0.86/+1.29, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- controller errors: none
### BL
- foot contact duty: 0.54
- abd: actual min/mean/max = +0.00/+0.06/+0.11, target min/mean/max = +0.06/+0.06/+0.06, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.69/-0.43/+0.00, target min/mean/max = -0.69/-0.43/-0.10, mean |tracking error| = 0.05 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.98/+1.38, target min/mean/max = +0.28/+0.96/+1.38, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.60
- abd: actual min/mean/max = -0.12/-0.09/+0.00, target min/mean/max = -0.08/-0.08/-0.08, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.69/-0.43/+0.00, target min/mean/max = -0.69/-0.44/-0.02, mean |tracking error| = 0.04 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.89/+1.30, target min/mean/max = +0.04/+0.87/+1.30, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- controller errors: none
