"""Fuzzy Logic Water Tank Level Controller.

This script implements a fuzzy inference system for controlling water tank level
using scikit-fuzzy. It compares two systems:
1. FULL system (5 rules) - includes rate-based feedback
2. SIMPLIFIED system (3 rules) - basic level control only

The script generates:
- Membership function plots
- 3D output surface plots
- 1D comparison slices
- Numerical evaluation summary

Author: Fuzzy Logic Lab
Date: December 2025
"""

import matplotlib.pyplot as plt
import numpy as np
import skfuzzy as fuzz
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from skfuzzy import control as ctrl


def create_fuzzy_variables() -> tuple[ctrl.Antecedent, ctrl.Antecedent, ctrl.Consequent]:
    """Create and configure fuzzy variables with membership functions.

    Returns:
        Tuple of (level, rate, valve) fuzzy variables
    """
    # INPUT 1: level (water tank level)
    # NOTE: Counter-intuitive naming from MATLAB FIS specification:
    #   'high' (mean=-1) represents LOW water level (needs opening valve)
    #   'low' (mean=+1) represents HIGH water level (needs closing valve)
    level = ctrl.Antecedent(np.linspace(-1.1, 1.1, 1001), "level")
    level["high"] = fuzz.gaussmf(level.universe, -1, 0.3)
    level["okay"] = fuzz.gaussmf(level.universe, 0, 0.3)
    level["low"] = fuzz.gaussmf(level.universe, 1, 0.3)

    # INPUT 2: rate (rate of change of level)
    rate = ctrl.Antecedent(np.linspace(-0.35, 0.35, 1001), "rate")
    rate["negative"] = fuzz.gaussmf(rate.universe, -0.1, 0.03)
    rate["none"] = fuzz.gaussmf(rate.universe, 0, 0.03)
    rate["positive"] = fuzz.gaussmf(rate.universe, 0.1, 0.03)

    # OUTPUT: valve (valve position control)
    valve = ctrl.Consequent(np.linspace(-1, 1, 1001), "valve")
    valve["close_fast"] = fuzz.trimf(valve.universe, [-1.0, -0.9, -0.8])
    valve["close_slow"] = fuzz.trimf(valve.universe, [-0.6, -0.5, -0.4])
    valve["no_change"] = fuzz.trimf(valve.universe, [-0.1, 0.0, 0.1])
    valve["open_slow"] = fuzz.trimf(valve.universe, [0.2, 0.3, 0.4])
    valve["open_fast"] = fuzz.trimf(valve.universe, [0.8, 0.9, 1.0])

    return level, rate, valve


def create_full_system(
    level: ctrl.Antecedent, rate: ctrl.Antecedent, valve: ctrl.Consequent
) -> tuple[ctrl.ControlSystem, ctrl.ControlSystemSimulation]:
    """Create the FULL fuzzy control system with 5 rules.

    Args:
        level: level Antecedent
        rate: rate Antecedent
        valve: valve Consequent

    Returns:
        Tuple of (ControlSystem, ControlSystemSimulation)
    """
    rules = [
        ctrl.Rule(level["okay"], valve["no_change"]),
        ctrl.Rule(level["low"], valve["open_fast"]),
        ctrl.Rule(level["high"], valve["close_fast"]),
        ctrl.Rule(level["okay"] & rate["positive"], valve["close_slow"]),
        ctrl.Rule(level["okay"] & rate["negative"], valve["open_slow"]),
    ]

    control_system = ctrl.ControlSystem(rules)
    return control_system, ctrl.ControlSystemSimulation(control_system)


def create_simple_system(
    level: ctrl.Antecedent, valve: ctrl.Consequent
) -> tuple[ctrl.ControlSystem, ctrl.ControlSystemSimulation]:
    """Create the SIMPLIFIED fuzzy control system with 3 rules.

    Note: This system does NOT use the 'rate' input.

    Args:
        level: level Antecedent
        valve: valve Consequent

    Returns:
        Tuple of (ControlSystem, ControlSystemSimulation)
    """
    rules = [
        ctrl.Rule(level["okay"], valve["no_change"]),
        ctrl.Rule(level["low"], valve["open_fast"]),
        ctrl.Rule(level["high"], valve["close_fast"]),
    ]

    control_system = ctrl.ControlSystem(rules)
    return control_system, ctrl.ControlSystemSimulation(control_system)


def evaluate_system(
    sim: ctrl.ControlSystemSimulation, level_value: float, rate_value: float | None = None
) -> float:
    """Evaluate a fuzzy control system for specific input values.

    Args:
        sim: ControlSystemSimulation instance
        level_value: input level value
        rate_value: input rate value (optional, only for full system)

    Returns:
        Crisp output value for valve
    """
    sim.input["level"] = level_value

    # Set rate input only if the system uses it
    if rate_value is not None and "rate" in [var.label for var in sim.ctrl.antecedents]:
        sim.input["rate"] = rate_value

    sim.compute()
    return sim.output["valve"]


def _plot_single_membership(
    variable: ctrl.Antecedent | ctrl.Consequent, title: str, filename: str
) -> None:
    """Plot membership functions for a single fuzzy variable.

    Args:
        variable: Fuzzy variable (Antecedent or Consequent)
        title: Plot title
        filename: Output filename
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    for label in variable.terms:
        ax.plot(variable.universe, variable[label].mf, label=label, linewidth=2)

    ax.set_xlabel(title, fontsize=12)
    ax.set_ylabel("Membership degree", fontsize=12)
    ax.set_title(f"Membership Functions: {title}", fontsize=14, fontweight="bold")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    print(f"Saved: {filename}")
    plt.close()


def plot_memberships(level: ctrl.Antecedent, rate: ctrl.Antecedent, valve: ctrl.Consequent) -> None:
    """Plot membership functions for all fuzzy variables.

    Args:
        level: level Antecedent
        rate: rate Antecedent
        valve: valve Consequent
    """
    _plot_single_membership(level, "Level", "mf_level.png")
    _plot_single_membership(rate, "Rate", "mf_rate.png")
    _plot_single_membership(valve, "Valve", "mf_valve.png")


def _evaluate_grid(
    control_system: ctrl.ControlSystem,
    level_grid: np.ndarray,
    rate_grid: np.ndarray,
    use_rate: bool = True,
) -> np.ndarray:
    """Evaluate control system over a 2D grid.

    Args:
        control_system: The fuzzy control system to evaluate
        level_grid: Array of level values
        rate_grid: Array of rate values
        use_rate: Whether to pass rate to the system

    Returns:
        2D array of valve outputs
    """
    output = np.zeros((len(rate_grid), len(level_grid)))

    for i, rate_val in enumerate(rate_grid):
        for j, level_val in enumerate(level_grid):
            sim = ctrl.ControlSystemSimulation(control_system)
            output[i, j] = (
                evaluate_system(sim, level_val, rate_val)
                if use_rate
                else evaluate_system(sim, level_val)
            )

    return output


def _plot_3d_surface(
    level_mesh: np.ndarray,
    rate_mesh: np.ndarray,
    z_data: np.ndarray,
    title: str,
    filename: str,
    cmap: str = "viridis",
) -> None:
    """Create and save a 3D surface plot.

    Args:
        level_mesh: 2D meshgrid of level values
        rate_mesh: 2D meshgrid of rate values
        z_data: 2D array of output values
        title: Plot title
        filename: Output filename
        cmap: Colormap name
    """
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection="3d")

    surf = ax.plot_surface(level_mesh, rate_mesh, z_data, cmap=cmap, edgecolor="none", alpha=0.9)

    ax.set_xlabel("Level", fontsize=12)
    ax.set_ylabel("Rate", fontsize=12)
    ax.set_zlabel("Valve", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    fig.colorbar(surf, shrink=0.5, aspect=5)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    print(f"Saved: {filename}")
    plt.close()


def plot_output_surfaces(
    ctrl_full: tuple[ctrl.ControlSystem, ctrl.ControlSystemSimulation],
    ctrl_simple: tuple[ctrl.ControlSystem, ctrl.ControlSystemSimulation],
) -> None:
    """Generate 3D surface plots for both fuzzy systems.

    Args:
        ctrl_full: Tuple of (ControlSystem, Simulation) for full system
        ctrl_simple: Tuple of (ControlSystem, Simulation) for simple system
    """
    control_system_full, _ = ctrl_full
    control_system_simple, _ = ctrl_simple

    # Create input grids
    level_grid = np.linspace(-1.1, 1.1, 51)
    rate_grid = np.linspace(-0.35, 0.35, 51)
    level_mesh, rate_mesh = np.meshgrid(level_grid, rate_grid)

    # Evaluate both systems
    print("\nEvaluating full system over grid...")
    z_full = _evaluate_grid(control_system_full, level_grid, rate_grid, use_rate=True)

    print("Evaluating simple system over grid...")
    z_simple = _evaluate_grid(control_system_simple, level_grid, rate_grid, use_rate=False)

    # Create plots
    _plot_3d_surface(
        level_mesh, rate_mesh, z_full, "Fuzzy Output Surface - FULL (5 rules)", "surface_full.png"
    )
    _plot_3d_surface(
        level_mesh,
        rate_mesh,
        z_simple,
        "Fuzzy Output Surface - SIMPLE (3 rules)",
        "surface_simple.png",
        cmap="plasma",
    )


def _evaluate_slice(
    control_system_full: ctrl.ControlSystem,
    control_system_simple: ctrl.ControlSystem,
    level_slice: np.ndarray,
    rate_value: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate both systems for a fixed rate value.

    Args:
        control_system_full: Full control system
        control_system_simple: Simple control system
        level_slice: Array of level values
        rate_value: Fixed rate value

    Returns:
        Tuple of (full_outputs, simple_outputs)
    """
    valve_full = np.zeros_like(level_slice)
    valve_simple = np.zeros_like(level_slice)

    for i, lev in enumerate(level_slice):
        sim_full = ctrl.ControlSystemSimulation(control_system_full)
        valve_full[i] = evaluate_system(sim_full, lev, rate_value)

        sim_simple = ctrl.ControlSystemSimulation(control_system_simple)
        valve_simple[i] = evaluate_system(sim_simple, lev)

    return valve_full, valve_simple


def _plot_comparison_slice(
    level_slice: np.ndarray,
    valve_full: np.ndarray,
    valve_simple: np.ndarray,
    rate_value: float,
    filename: str,
) -> None:
    """Create and save a comparison plot for a single slice.

    Args:
        level_slice: Array of level values
        valve_full: Full system outputs
        valve_simple: Simple system outputs
        rate_value: Rate value for this slice
        filename: Output filename
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(level_slice, valve_full, "b-", linewidth=2, label="Full system (5 rules)")
    ax.plot(level_slice, valve_simple, "r--", linewidth=2, label="Simple system (3 rules)")

    ax.set_xlabel("Level", fontsize=12)
    ax.set_ylabel("Valve", fontsize=12)
    ax.set_title(
        f"Comparison: Full vs Simple System (rate = {rate_value})",
        fontsize=14,
        fontweight="bold",
    )
    ax.legend(loc="best", fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    print(f"Saved: {filename}")
    plt.close()


def plot_slices(
    ctrl_full: tuple[ctrl.ControlSystem, ctrl.ControlSystemSimulation],
    ctrl_simple: tuple[ctrl.ControlSystem, ctrl.ControlSystemSimulation],
) -> None:
    """Generate 1D slice plots comparing full and simple systems.

    Args:
        ctrl_full: Tuple of (ControlSystem, Simulation) for full system
        ctrl_simple: Tuple of (ControlSystem, Simulation) for simple system
    """
    control_system_full, _ = ctrl_full
    control_system_simple, _ = ctrl_simple

    level_slice = np.linspace(-1.1, 1.1, 201)

    # Define slices to plot
    slices = [(0.0, "rate0"), (-0.1, "rateNeg"), (0.1, "ratePos")]

    for rate_val, label in slices:
        print(f"\nGenerating slice: rate = {rate_val}")
        valve_full, valve_simple = _evaluate_slice(
            control_system_full, control_system_simple, level_slice, rate_val
        )
        _plot_comparison_slice(
            level_slice, valve_full, valve_simple, rate_val, f"slice_{label}_full_vs_simple.png"
        )


def print_evaluation_summary(
    ctrl_full: tuple[ctrl.ControlSystem, ctrl.ControlSystemSimulation],
    ctrl_simple: tuple[ctrl.ControlSystem, ctrl.ControlSystemSimulation],
) -> None:
    """Print numerical evaluation summary for both systems.

    Args:
        ctrl_full: Tuple of (ControlSystem, Simulation) for full system
        ctrl_simple: Tuple of (ControlSystem, Simulation) for simple system
    """
    control_system_full, _ = ctrl_full
    control_system_simple, _ = ctrl_simple

    print("\n" + "=" * 70)
    print("NUMERICAL EVALUATION SUMMARY")
    print("=" * 70)
    print(f"{'Level':<10} {'Rate':<10} {'Full System':<20} {'Simple System':<20}")
    print("-" * 70)

    # Test cases: various level and rate combinations
    test_cases = [
        (-0.5, 0.0),
        (0.0, 0.1),
        (0.0, -0.1),
        (0.5, 0.0),
        (-1.0, 0.0),
        (1.0, 0.0),
        (0.0, 0.0),
        (-0.3, 0.1),
        (0.3, -0.1),
    ]

    for level_val, rate_val in test_cases:
        sim_full = ctrl.ControlSystemSimulation(control_system_full)
        valve_full = evaluate_system(sim_full, level_val, rate_val)

        sim_simple = ctrl.ControlSystemSimulation(control_system_simple)
        valve_simple = evaluate_system(sim_simple, level_val)

        print(f"{level_val:<10.2f} {rate_val:<10.2f} {valve_full:<20.4f} {valve_simple:<20.4f}")

    print("=" * 70)
    print("\nKEY OBSERVATIONS:")
    print("- Full system (5 rules) incorporates rate feedback for finer control")
    print("- Simple system (3 rules) responds only to level magnitude")
    print("- When rate ≠ 0, full system shows different behavior vs simple system")
    print("- Both systems converge at extreme level values")
    print("=" * 70 + "\n")


def main() -> None:
    """Main execution function."""
    print("\n" + "=" * 70)
    print("FUZZY LOGIC WATER TANK CONTROLLER - LAB 2")
    print("=" * 70 + "\n")

    # Step 1: Create fuzzy variables
    print("Step 1: Creating fuzzy variables...")
    level, rate, valve = create_fuzzy_variables()
    print("✓ Created fuzzy variables: level, rate, valve\n")

    # Step 2: Build both control systems
    print("Step 2: Building control systems...")
    ctrl_full = create_full_system(level, rate, valve)
    print("✓ Built FULL system with 5 rules")

    ctrl_simple = create_simple_system(level, valve)
    print("✓ Built SIMPLE system with 3 rules\n")

    # Step 3: Plot membership functions
    print("Step 3: Generating membership function plots...")
    plot_memberships(level, rate, valve)
    print()

    # Step 4: Generate 3D output surfaces
    print("Step 4: Generating 3D output surface plots...")
    plot_output_surfaces(ctrl_full, ctrl_simple)
    print()

    # Step 5: Generate 1D comparison slices
    print("Step 5: Generating 1D comparison slices...")
    plot_slices(ctrl_full, ctrl_simple)
    print()

    # Step 6: Print numerical summary
    print("Step 6: Generating numerical evaluation summary...")
    print_evaluation_summary(ctrl_full, ctrl_simple)

    print("=" * 70)
    print("ALL TASKS COMPLETED SUCCESSFULLY!")
    print("Generated files:")
    for filename in [
        "mf_level.png",
        "mf_rate.png",
        "mf_valve.png",
        "surface_full.png",
        "surface_simple.png",
        "slice_rate0_full_vs_simple.png",
        "slice_rateNeg_full_vs_simple.png",
        "slice_ratePos_full_vs_simple.png",
    ]:
        print(f"  - {filename}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
