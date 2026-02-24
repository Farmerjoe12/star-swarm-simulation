# star-swarm-simulation
### Star Swarm is as high performance astrophysical simulation built for the GPU with Python and NVIDIA Warp.

![The Star Swarm](<media/Sequence  1.gif>)

### Some goals of this project include:
1. Learn high performance real time GPU computing
2. Become more competent in Python
3. Do a fun project

### Techical Overview
The simulation is built around Velocity Verlet integration, which is utilized in this case to provide positional stability for the stars in their gravitational orbits.

The Verlet integration is neat because it is a multi step calculation which involves calculating velocity at a half time step and then calculating the new position of a moving star based on the half time velocity, before finally calculating velocity at a new time step.

This provides a more predictable behavior and conserves energy in the system.

![The Velocity Verlet Equation](media/VelocityVerletIntegration.png)

As IRL, each star in the simulation is affected by the gravity of every other star in the "universe". 

This is highly interesting to consider, but also to program - and because of the gravitational influence by all the other stars, it also comes with a significant performance impact.

The function being used to calculate the gravitation acceleration of each star runs O(N^2) in real time. In the case of 10,000 stars, there are millions and millions of calculations being done every single frame.

Thanks to the power of NVIDIA GPU's - in my case a GTX 1660 - I'm able to simulate that 10,000 star cluster in real time, at 90 fps (which is pretty impressive).

### The Nitty Gritty
The star swarm cluster that's shown on this page was preloaded in a state of Virial Equilibrium using a Plummer Sphere distribution. 

The reason for doing this is two-fold: 
1. If the stars aren't given an initial position and velocity relative to one another in a specific configuration at the beginning of the simulation, they will immediately fly away from eachother into deep space.
2. If all the stars launch into space, the simulation would be boring to watch
3. Most significantly, the simulation would be pretty useless IRL because astrophysicists have found that globular clusters of stars in our universe arrange themselves in a simliar density profile

### Some Things to Note
You'll see a gradient of colors and sizes of "stars" in the simulation. The smallest stars are red and have the lowest mass, where the largest are blue and have the highest mass. 

The smaller planets move faster under the influence of gravity from other stars.

The "core" of the simulation is a cluster of thousands of stars tightly packed that are rapidly orbiting and shuffling around eachother due to the immense gravitational forces.

![An image of a Globular Cluster](media/M13-Globular-Cluster.png)

### NVIDIA Warp
The simulation is written in Python with the Warp library from NVIDIA. This gives me as a developer very low level access to the raw computational power of the GPU but at the high level of Python - best of both worlds!

The repetitive calculations done every frame of the simulation are done in parallelized kernels - Warp handles this automatically - where thousands of threads are spun up to calculate the positions, velocities, and accelerations of every star.

### Performance Considerations
As mentioned previously, this simulation is running a brute force algorithm at O(N^2) time complexity. With an average computer we can still do some pretty cool simulations at 10,000 stars. But if we wanted to really turn up the heat to do 1,000,000 stars, the metal would surely melt under the mind boggling billions of calculations that would have to be done every frame.

The reason this equation is so computationally expensive is because it must be executed for each star in relation to *every other star* in the galaxy, no matter the distance. So, even extremely far away stars whose gravitational pull is quite small to be negligible, the force of its gravitational attraction is still being calculated.

![Net Gravitational Force Calculation](media/NetAcceleration.png)

The next phase of this project to increase the speed and flexibility significantly would be to implement a Barnes-Hut algorithm which would reduce the complexity to O(n log n).

### About Me
I am interested in the place where high performance computing, physics simulations, and gaming intersect with the compute hardware. 

This project serves as a case study for me to dive into GPU compute and advanced simulations.
