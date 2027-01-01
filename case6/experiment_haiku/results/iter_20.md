# Iteration 20 results

**SCORE (torso +x when the ball left the dish, or at 10s if it never did): +5.021 m**

- BALL: stayed in the dish for the whole run. Furthest from the centre 0.086 m (the rim is at 0.09).
- final torso position: x=+5.021 y=-0.460 z=0.486 (started at x=0, y=0, z=0.56)
- final torso roll=+0.01 pitch=+0.01 yaw=-0.13 rad; upside down: False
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
- iter 20: +5.021 m

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00
 0.5  +0.00  +0.00  0.53  -0.00  -0.00  +0.00  +0.02
 1.0  +0.01  +0.01  0.52  +0.01  -0.01  -0.01  +0.05
 1.5  +0.06  -0.00  0.51  +0.01  -0.02  -0.01  +0.25
 2.0  +0.16  -0.02  0.50  +0.04  -0.00  +0.07  +0.29
 2.5  +0.32  -0.01  0.50  +0.04  +0.00  +0.05  +0.43
 3.0  +0.51  +0.01  0.49  +0.01  -0.01  -0.02  +0.48
 3.5  +0.79  -0.01  0.49  +0.03  +0.01  -0.09  +0.66
 4.0  +1.08  -0.03  0.49  +0.01  +0.01  -0.15  +0.73
 4.5  +1.40  -0.06  0.49  -0.01  -0.00  -0.15  +0.72
 5.0  +1.74  -0.10  0.49  -0.00  +0.01  -0.13  +0.73
 5.5  +2.07  -0.14  0.49  +0.00  +0.01  -0.14  +0.75
 6.0  +2.39  -0.17  0.49  -0.00  +0.00  -0.15  +0.73
 6.5  +2.72  -0.21  0.49  -0.01  +0.00  -0.14  +0.73
 7.0  +3.05  -0.25  0.49  +0.00  +0.01  -0.13  +0.75
 7.5  +3.38  -0.28  0.49  -0.00  +0.01  -0.15  +0.74
 8.0  +3.71  -0.31  0.49  -0.01  +0.00  -0.14  +0.71
 8.5  +4.04  -0.36  0.49  +0.01  +0.01  -0.13  +0.75
 9.0  +4.36  -0.39  0.49  -0.00  +0.01  -0.15  +0.74
 9.5  +4.69  -0.42  0.49  -0.01  +0.00  -0.13  +0.71
```

## Ball position in the dish (every 0.2 s; metres from the centre, torso frame; rim at 0.09)
```
   t  forward     left  distance
 0.0   +0.000   +0.000     0.000
 0.2   +0.001   -0.006     0.006
 0.4   -0.004   +0.006     0.007
 0.6   -0.008   +0.021     0.022
 0.8   -0.010   +0.011     0.015
 1.0   -0.007   -0.025     0.026
 1.2   -0.007   -0.017     0.018
 1.4   -0.018   -0.017     0.025
 1.6   -0.040   -0.019     0.044
 1.8   -0.038   +0.004     0.038
 2.0   -0.005   +0.018     0.018
 2.2   +0.011   -0.004     0.011
 2.4   -0.005   -0.030     0.031
 2.6   -0.011   -0.055     0.056
 2.8   -0.035   -0.044     0.056
 3.0   -0.028   -0.016     0.032
 3.2   -0.020   +0.026     0.033
 3.4   -0.042   +0.055     0.069
 3.6   -0.010   +0.033     0.035
 3.8   +0.005   -0.009     0.010
 4.0   +0.019   -0.050     0.053
 4.2   +0.019   -0.062     0.064
 4.4   -0.018   -0.014     0.023
 4.6   -0.026   +0.040     0.048
 4.8   -0.038   +0.077     0.086
 5.0   -0.013   +0.063     0.064
 5.2   +0.033   +0.001     0.033
 5.4   +0.028   -0.051     0.059
 5.6   +0.022   -0.078     0.081
 5.8   -0.020   -0.036     0.041
 6.0   -0.040   +0.032     0.051
 6.2   -0.024   +0.073     0.077
 6.4   -0.015   +0.070     0.071
 6.6   +0.026   +0.013     0.029
 6.8   +0.022   -0.041     0.047
 7.0   +0.010   -0.062     0.063
 7.2   +0.004   -0.043     0.043
 7.4   -0.029   +0.016     0.033
 7.6   -0.025   +0.053     0.059
 7.8   -0.024   +0.061     0.066
 8.0   +0.005   +0.029     0.029
 8.2   +0.034   -0.021     0.040
 8.4   +0.012   -0.042     0.044
 8.6   +0.005   -0.044     0.044
 8.8   -0.022   -0.005     0.023
 9.0   -0.030   +0.035     0.046
 9.2   -0.011   +0.045     0.046
 9.4   -0.006   +0.034     0.035
 9.6   +0.022   -0.003     0.023
 9.8   +0.008   -0.025     0.027
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: .#####..###..###.####..##...###..##...##...##...##...##...##...##...##...##...##...##...##...##...##
FR: .########.###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..
BL: .############..###...##...##..###..###..###..###..###..###..###..###..###..###..###..###..###..###..
BR: .#####.###..###...###.####.####.###..###...##...##...##...##...##...##...##...##...##...##...##...##
```

## Per-limb statistics
### FL
- foot contact duty: 0.58
- abd: actual min/mean/max = -0.03/-0.00/+0.05, target min/mean/max = -0.02/-0.00/+0.01, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.63/-0.40/+0.00, target min/mean/max = -0.63/-0.41/-0.14, mean |tracking error| = 0.04 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.84/+1.16, target min/mean/max = +0.27/+0.81/+1.17, mean |tracking error| = 0.05 rad, torque-saturated 0% of the time
- controller errors: none
### FR
- foot contact duty: 0.57
- abd: actual min/mean/max = -0.10/-0.06/+0.02, target min/mean/max = -0.06/-0.05/-0.00, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.69/-0.42/+0.00, target min/mean/max = -0.68/-0.42/-0.06, mean |tracking error| = 0.05 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.86/+1.25, target min/mean/max = +0.13/+0.84/+1.25, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- controller errors: none
### BL
- foot contact duty: 0.54
- abd: actual min/mean/max = +0.00/+0.06/+0.11, target min/mean/max = +0.06/+0.06/+0.06, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.67/-0.42/+0.00, target min/mean/max = -0.66/-0.42/-0.10, mean |tracking error| = 0.05 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.94/+1.28, target min/mean/max = +0.28/+0.93/+1.28, mean |tracking error| = 0.05 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.61
- abd: actual min/mean/max = -0.14/-0.09/+0.00, target min/mean/max = -0.08/-0.08/-0.08, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.67/-0.42/+0.00, target min/mean/max = -0.66/-0.42/-0.02, mean |tracking error| = 0.04 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.87/+1.22, target min/mean/max = +0.04/+0.85/+1.23, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- controller errors: none
