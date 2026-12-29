# Class Imbalance (Training Split)

Counted on the 450 frames of `train.csv`. Loss weight = boxes of that region / (2 x boxes of that class).

| Region | Class | Boxes | Share | Loss weight |
|---|---|---|---|---|
| Eyes | open | 770 | 85.6% | 0.5844 |
| Eyes | closed | 130 | 14.4% | 3.4615 |
| Mouth | not yawning | 406 | 90.8% | 0.5505 |
| Mouth | yawning | 41 | 9.2% | 5.4512 |

Imbalance: 5.9 to 1 for eyes, 9.9 to 1 for mouths.
