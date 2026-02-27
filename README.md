# star-swarm-simulation
### Star Swarm is as high performance astrophysical simulation built for the GPU with Python and NVIDIA Warp.

![The Star Swarm](<media/Sequence  1.gif>)

### Summary 
Star Swarm seems to be the *Hello World* simulation for GPU Performance Engineering. I've chosen Python and the NVIDIA Warp library to write this simulation because the Warp library provides great low level access to the GPU through JIT runtime compilation turning easy to read and write Python code into x86 and CUDA level Kernel code.

This is a naive implementation of kernel programming. The acceleration accumulation function that makes the "stars" move is a brute force O(N^2) algorithm.

At this time, there's much room for improvement in this program - refactoring and explicit memory management that would make it SCREAM on the silicon - specifically improving memory bandwidth and computational throughput.

A short list of the next steps to upgrade the simulation:
1. Memory Tiling; pulling chunks of stars into Shared Memory to sidestep latency of fetching from Global Memory
2. Barnes-Hut; computing gravitational acceleration for stars using quadtrees reducing the complexity to O(N log N)

### Some goals of this project include:
1. Dig in to high performance real time GPU computing
2. Become more competent in Python
3. Do a fun project

### Techical Overview
The simulation uses Velocity Verlet integration to provide positional stability for the stars in their gravitational orbits.

![The Velocity Verlet Equation](media/VelocityVerletIntegration.png)

As IRL, each star in the simulation is affected by the gravity of every other star in the "universe". Because of that universal influence, calculating the gravitational acceleration of each star runs O(N^2) in real time. In the case of 10,000 stars, there are millions and millions of calculations being done every single frame.

Thanks to the power of NVIDIA GPU's - in my case a GTX 1660 - I'm able to simulate that 10,000 star cluster in real time, at 90 fps (which is pretty impressive).

With an algorithmic performance of O(N^2), it's critical to utilize the compute power of the GPU fully. The star velocity, position, and acceleration calculations are embarassingly parallel and are great subjects for NVIDIA Warp kernels. 

### Some Things to Note

The star swarm cluster that's shown on this page was preloaded in a state of Virial Equilibrium using a Plummer Sphere distribution. 

You'll see a gradient of colors and sizes of "stars" in the simulation. The smallest stars are red and have the lowest mass, where the largest are blue and have the highest mass. 

The smaller planets move faster under the influence of gravity from other stars.

The "core" of the simulation is a cluster of thousands of stars tightly packed that are rapidly orbiting and shuffling around eachother due to the immense gravitational forces.

![An image of a Globular Cluster](media/M13-Globular-Cluster.png)

### NVIDIA Warp
The simulation is written in Python with the Warp library from NVIDIA. This gives me as a developer very low level access to the raw computational power of the GPU but at the high level of Python - best of both worlds!

The Warp library provides significant low-level access to the NVIDIA GPU through Just In Time compilation right from Python code. So we get to spend more time exploiting every last cycle in the SMs rather than writing verbose and explicit memory management code.

The repetitive calculations done every frame of the simulation are done in parallelized kernels - Warp handles this automatically - where thousands of threads are spun up to calculate the positions, velocities, and accelerations of every star.

### Performance Considerations
As mentioned previously, this simulation is running a brute force algorithm at O(N^2) time complexity. With an average computer we can still do some pretty cool simulations at 10,000 stars. But if we wanted to really turn up the heat to do 1,000,000 stars, the metal would surely melt under the mind boggling billions of calculations that would have to be done every frame.

The reason this equation is so computationally expensive is because it must be executed for each star in relation to *every other star* in the galaxy, no matter the distance. So, even extremely far away stars whose gravitational pull is quite small to be negligible, the force of its gravitational attraction is still being calculated.

![Net Gravitational Force Calculation](media/NetAcceleration.png)

The next phase of this project to increase the speed and flexibility significantly would be to implement a Barnes-Hut algorithm which would reduce the complexity to O(n log n).

### About Me
I am interested in the place where high performance computing, physics simulations, and gaming intersect with the compute hardware. 

This project serves as a case study for me to dive into GPU compute and advanced simulations.
