# Whitworth Quick-Return Mechanism Simulator

<p align="center">

Interactive Engineering Software for Mechanism Synthesis, Kinematic Analysis, Dynamic Analysis, and Motion Visualization

</p>

---

## Overview

The **Whitworth Quick-Return Mechanism Simulator** is a Python-based engineering simulation tool that automatically synthesizes and analyzes a Whitworth quick-return mechanism satisfying prescribed motion constraints.

Unlike conventional coursework implementations, this project combines **mechanism synthesis**, **kinematic analysis**, **interactive visualization**, and **numerical verification** into a single software package.

The application allows users to modify mechanism dimensions in real time, automatically recompute the geometry, verify loop-closure equations, and visualize the complete mechanism motion together with position, velocity, and acceleration analyses.

---

## Key Features

### Mechanism Synthesis

- Automatic Whitworth quick-return mechanism synthesis
- Parameterized geometry generation
- Generic design supporting arbitrary dimensions
- Automatic quick-return ratio computation
- Revolute and prismatic joint mechanism

---

### Interactive Simulation

- Real-time mechanism animation
- Live parameter editing
- Pause / Resume animation
- Speed control
- Exact Position A / B / C inspection

---

### Kinematic Analysis

- Position analysis
- Velocity analysis
- Acceleration analysis
- Angular velocity computation
- Angular acceleration computation
- Slider motion analysis
- Object center motion analysis

---

### Numerical Verification

The simulator continuously validates

- Position loop closure
- Velocity loop closure
- Acceleration loop closure
- Vector-loop residual errors

ensuring the synthesized mechanism satisfies the governing kinematic equations.

---

### Dynamic Analysis

The project computes

- Link positions
- Link velocities
- Link accelerations
- Joint trajectories
- Driving link motion
- Quick-return characteristics

The framework is designed to be extended for complete force and torque analysis.

---

### Output Generation

The software automatically generates

- SVG kinematic diagrams
- CSV numerical data
- Text-based analysis report
- Interactive animation
- Motion visualization

---

# Workflow

```text
User Parameters
        │
        ▼
Mechanism Synthesis
        │
        ▼
Geometry Solver
        │
        ▼
Position Analysis
        │
        ▼
Velocity Analysis
        │
        ▼
Acceleration Analysis
        │
        ▼
Loop Closure Verification
        │
        ▼
Animation + Reports
```

---

# Software Architecture

```
.
├── animation.py
├── kinematic_analysis.py
├── kinematic_analysis_animation.py
├── main.py
│
├── reports
│
├── diagrams
│
├── exports
│
├── assets
│
└── README.md
```

---

# Technologies Used

- Python
- NumPy
- Matplotlib
- Dataclasses
- Object-Oriented Programming
- Computational Geometry
- Numerical Methods
- Mechanism Design
- Planar Kinematics

---

# Engineering Concepts

The simulator implements

- Whitworth Quick Return Mechanism
- Four-Bar Linkage Principles
- Slider-Crank Kinematics
- Vector Loop Equations
- Position Synthesis
- Velocity Analysis
- Acceleration Analysis
- Numerical Root Solving
- Computational Mechanism Design

---

# Mathematical Model

The simulation solves the complete mechanism using

- Position loop equations
- Velocity loop equations
- Acceleration loop equations
- Numerical geometric constraints
- Continuous loop-closure validation

instead of relying on manually predefined configurations.

---

# Interactive Controls

Users can modify

- O₂–O₄ Distance
- Crank Radius
- Object Size
- Drop at 45°
- Drop at 90°
- Shape Geometry

The mechanism is automatically recomputed without restarting the application.

---

# Generated Outputs

The software produces

- Mechanism animation
- Position diagrams
- Velocity diagrams
- Acceleration diagrams
- Loop closure validation
- SVG engineering drawings
- CSV numerical datasets
- Text-based analysis reports

---

# Example Results

The simulator verifies

✔ Position A

✔ Position B

✔ Position C

✔ Quick Return Motion

✔ Position Loop Closure

✔ Velocity Loop Closure

✔ Acceleration Loop Closure

---

# Future Improvements

- Dynamic force analysis
- Input torque computation
- CAD export
- 3D visualization
- Optimization-based synthesis
- Multi-link mechanism library
- Web-based interactive interface

---

# Why this project?

This project was developed to demonstrate how computational methods can automate classical mechanism design.

Instead of manually solving vector-loop equations for individual configurations, the software synthesizes the mechanism, validates its motion numerically, and provides interactive visualization together with engineering analysis.

The framework is generic and can easily be extended to different mechanism dimensions and motion constraints.

---

# Author

**Vishnu Vardhan Gowd Ramagowni**

Mechanical & Aerospace Engineering

Indian Institute of Technology Hyderabad

---

# License

This project is released under the MIT License.
