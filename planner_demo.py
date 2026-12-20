"""Compare two ways to spend the first observation on a synthetic island."""
import numpy as np

from solve_v6 import H, W, NUM_CLASSES, PLAINS, SETTLEMENT, plan_viewports


def example():
    terrain = np.full((H, W), PLAINS)
    terrain[4:7, 4:7] = SETTLEMENT
    # A mock model is confident in the northwest but uncertain in the southeast.
    prior = np.zeros((H, W, NUM_CLASSES))
    prior[..., 0] = 1
    prior[4:7, 4:7] = np.eye(NUM_CLASSES)[1]
    prior[26:38, 26:38] = 1 / NUM_CLASSES
    return terrain, prior


def main():
    terrain, prior = example()
    print("One observation. Nine settlements in the northwest, uncertainty in the southeast.")
    for label, prediction in [("Terrain alone", None), ("Terrain + uncertainty", prior)]:
        (x, y, w, h), = plan_viewports(terrain, 1, prediction)
        settlements = np.count_nonzero(terrain[y:y + h, x:x + w] == SETTLEMENT)
        uncertain = np.count_nonzero(prior[y:y + h, x:x + w].max(axis=-1) < 1)
        print(f"{label:23} window ({x:2}, {y:2})  {settlements} settlements  "
              f"{uncertain:3} uncertain cells")


if __name__ == "__main__":
    main()
