import numpy as np
import warp as wp
import warp.render

'''
This file slightly builds upon warpbodies.py by adding mass based color and radii to the stars

It's basically just a for funsises addition that was a stepping stone before 
implementing the plummer sphere distribution.
'''

# define some parameters for the n-body simulation
grav = 1.0
sys_mass = 1.0
n_stars = 1_000
star_mass = sys_mass / n_stars
softening = 0.01
softening_sq = softening * softening
system_radius = 5.0
star_radius = 0.01
vinit = 0
dt = 0.05 # time step for the integration default 0.0005

# init renderer
renderer = wp.render.OpenGLRenderer(
    title="Warp Bodies",
    screen_width=1920, 
    screen_height=1080
)

# put the stars somewhere in the system, domain [-1, 1]
rng = np.random.default_rng(12345)
positions_np = rng.uniform(low=-system_radius, high=system_radius, size=(n_stars, 3))
positions = wp.array(positions_np, dtype=wp.vec3)

# give each star an initial velocity
vinit_np = rng.uniform(low=-vinit, high=vinit, size=(n_stars, 3))
velocities = wp.array(vinit_np, dtype=wp.vec3) 

# track the accelerations of the stars?
accelerations = wp.array(np.full((n_stars, 3), 0.0), dtype=wp.vec3)

# randomly generate masses for the stars then normalize them to sum to sys_mass
random_masses_np = rng.uniform(low=0.000001, high=0.1, size=(n_stars,))
normalized_masses_np = random_masses_np / np.sum(random_masses_np) * sys_mass

# grab min and max masses
min_mass = np.min(normalized_masses_np)
max_mass = np.max(normalized_masses_np)
star_masses = wp.array(normalized_masses_np.astype(np.float32), dtype=float)

# calculate star radii based on mass 
scale_factor = 0.25
radii_np = (star_masses**(1.0/3.0)) * scale_factor
star_radii = wp.array(radii_np, dtype=float)

# color array for the stars, small stars are red, blue are hot
colors_np = np.zeros((n_stars, 3), dtype=np.float32)
for i in range(n_stars):
    t = (normalized_masses_np[i] - min_mass) / (max_mass - min_mass)
    colors_np[i] = [1.0 - t, 0.0, t]
star_colors = wp.array(colors_np, dtype=wp.vec3)

# convert the star radii and colors to numpy arrays for rendering
star_radii_np = star_radii.numpy()
star_colors_np = star_colors.numpy()

# do the first step of the verlet integration to update the positions of the stars
# finishes to calculate position with half step velocity, and update the velocity with half step velocity
@wp.kernel
def integrate(positions: wp.array(dtype=wp.vec3), 
              velocities: wp.array(dtype=wp.vec3), 
              accelerations: wp.array(dtype=wp.vec3),
              dt: float):
    
    i = wp.tid()

    # calculate half step velocity 
    v_half = velocities[i] + 0.5 * accelerations[i] * dt
    
    # update velocity with half step velocity
    velocities[i] = v_half

    # calculate position with half step velocity
    positions[i] = positions[i] + v_half * dt


# compute the gravity on each star due to all the other stars and update the accelerations
@wp.kernel
def compute_gravity(positions: wp.array(dtype=wp.vec3), 
              accelerations: wp.array(dtype=wp.vec3),
              star_masses: wp.array(dtype=float),
              softening_sq: float,
              grav: float):
    
    i = wp.tid()

    # compute the acceleration on each star due to all the other stars
    # using Newton's law of gravitation with softening to prevent singularities
    total_acceleration = wp.vec3(0.0, 0.0, 0.0)

    for j in range(n_stars):
        if i != j:
            r_vec = positions[j] - positions[i]

            # Use dot(r_vec, r_vec) for r_squared
            r_sq = wp.dot(r_vec, r_vec) + softening_sq
            
            # The (r^2 + eps^2)^(-3/2) term
            inv_r_dist = 1.0 / wp.sqrt(r_sq)
            inv_r_cube = inv_r_dist * inv_r_dist * inv_r_dist
            
            # Accel += G * mass_j * r_vector / r^3
            total_acceleration += grav * star_masses[j] * r_vec * inv_r_cube
            
    accelerations[i] = total_acceleration

# finish updating velocity using the new acceleration
@wp.kernel
def update_velocities(velocities: wp.array(dtype=wp.vec3), 
              accelerations: wp.array(dtype=wp.vec3),
              dt: float):
    
    i = wp.tid()

    # update velocity from half step velocities
    velocities[i] = velocities[i] + 0.5 * accelerations[i] * dt


# visualize the stars
def render():
    renderer.render_points(points=positions, 
                           name="stars", 
                           radius=star_radii_np,
                           colors=star_colors_np)
    renderer.end_frame()


# fire it up
while renderer.is_running():
    # step 1 calculate half step and move the stars
    wp.launch(integrate, dim=(n_stars,), inputs=[positions, velocities, accelerations, dt])

    # step 2 compute gravity with the new positions and update the accelerations
    wp.launch(compute_gravity, dim=(n_stars,), inputs=[positions, accelerations, star_masses, softening_sq, grav])

    # step 3 update the velocities with the new accelerations
    wp.launch(update_velocities, dim=(n_stars,), inputs=[velocities, accelerations, dt])

    wp.synchronize()  # wait for the kernels to finish before the next step

    # render the stars
    render()

renderer.clear()