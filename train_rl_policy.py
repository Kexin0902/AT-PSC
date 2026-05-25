import numpy as np
import torch
import pickle
from scipy.integrate import odeint
import monthlynewRL

print(dir(monthlynewRL))  # Expected to display available objects, including MounthlyNewRL, PPO, and NTrainingSystem

from monthlynewRL import MounthlyNewRL, PPO, NTrainingSystem


def main():
    # Initialize patient parameters

    # Generic example
    # patient = {
    #     'r_S': 0.027,
    #     'r_R': 0.027,
    #     'K': 1,
    #     'S0': 0.75 * 0.999,
    #     'R0': 0.75 * 0.001,
    #     'a': 0.00,
    #     'b': 0.00
    # }

    # Patient 1
    """
    patient = {
        'S0': 0.095938486,
        'R0': 0.004061514,
        'K': 1,
        'a': 0.008770703,
        'b': 0.008770703,
        'r_S': 0.027,
        'r_R': 0.014360155
    }
    """

    # Patient 2
    patient = {
        'S0': 0.099999,
        'R0': 0.000001,
        'K': 1,
        'a': 0.012420991,
        'b': 0.012420991,
        'r_S': 0.027,
        'r_R': 0.02208997
    }

    # Patient 3
    """
    patient = {
        'S0': 0.425670351,
        'R0': 0.00000426,
        'K': 1,
        'a': 0.007868217,
        'b': 0.007868217,
        'r_S': 0.027,
        'r_R': 0.020792799
    }
    """

    # Patient 4
    """
    patient = {
        'S0': 0.099016951,
        'R0': 0.000983049,
        'K': 1,
        'a': 0.011190828,
        'b': 0.011190828,
        'r_S': 0.027,
        'r_R': 0.014873159
    }
    """

    # Patient 5
    """
    patient = {
        'S0': 0.099658968,
        'R0': 0.000341032,
        'K': 1,
        'a': 0.001331932,
        'b': 0.001331932,
        'r_S': 0.027,
        'r_R': 0.007909606
    }
    """

    # Patient 6
    """
    patient = {
        'S0': 0.09999875,
        'R0': 0.00000125,
        'K': 1,
        'a': 0.012001554,
        'b': 0.012001554,
        'r_S': 0.027,
        'r_R': 0.021196504
    }
    """

    # Patient 7
    """
    patient = {
        'S0': 0.10274821,
        'R0': 0.00000103,
        'K': 1,
        'a': 0.009488395,
        'b': 0.009488395,
        'r_S': 0.027,
        'r_R': 0.018761266
    }
    """

    # Initialize the training system
    system = NTrainingSystem(patient)

    print("Training started...")
    system.train(total_episodes=100000)
    print("Training completed!")

    # Save training results
    system.save_training_results('monthpatient2.3.pkl')

    # Print best-policy information
    print(f"Best TTP policy: {system.best_ttp} days (Episode {system.best_episode})")


if __name__ == "__main__":
    main()