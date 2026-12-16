# Title: Comparing Two Ways to Do Quantum Phase Estimation on Real Hardware

## Lecture: Lecture 7 (Quantum Fourier Transform and Quantum Phase Estimation)

## Description:

Quantum phase estimation (QPE) is the method from Lecture 7 for reading out a hidden phase, and it is a key step in Shor’s algorithm. The version we learned uses several extra qubits and an inverse quantum Fourier transform. There is also an “iterative” version that uses only one extra qubit: it measures one bit of the answer at a time and uses each result to adjust the next step. Our question is: on real IBM quantum hardware, which version gives more accurate answers?

To keep things simple and easy to check, we will estimate the phase of a single-qubit phase gate, where we choose the phase ourselves and therefore know the correct answer. We will build both versions in Qiskit and ask each one for 2 to 6 bits of precision. We will run them first on the Aer simulator without noise, then on Aer with a realistic noise model, and finally on real IBM hardware. For each case we will measure how often each method returns the correct answer and how far off it is when it is wrong, and we will compare the results to what theory predicts.

This goes beyond the lecture, which only covered the standard version. We will implement the iterative version using Qiskit’s mid-circuit measurement features, compare the size of the two circuits, and study how noise affects each one on real hardware.