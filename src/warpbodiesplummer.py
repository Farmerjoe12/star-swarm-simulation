import numpy as np
import warp as wp
import warp.render

'''
This is the main file for the n-body simulation using the plummer sphere distribution.

I found that as I was writing this code it began to get too complex to write in "script style",
so I ended up writing most of the code in functions and then calling those functions from the main loop.

I'm quite happy with how it turned out.
'''
rng = np.random.default_rng(12345)

renderer = wp.render.OpenGLRenderer(
    title="Warp Bodies",
    screen_width=1920, 
    screen_height=1080,
    draw_grid=False,
    draw_axis=False,
    draw_sky=False,
    background_color=(0.0, 0.0, 0.0),
    vsync=True
)

def setup_plummer_positions(n_stars, scale_factor):
    # Generating a plummer sphere distribution of stars

    # generate random spherical coordinates by first calculating a radius based on the plummer mass profile
    # using inverse transform sampling to get the radius distribution, using a small ofset to prevent singularity at r=0
    u = rng.uniform(1e-6, 1.0, size=n_stars)  # uniform random numbers in (1e-6, 1) (vectorized list)
    r = scale_factor / np.sqrt(u**(-2.0/3.0) - 1.0)  # plummer radius distribution (vectorized list)

    # generate spherical angles
    phi = rng.uniform(0.0, 2 * np.pi, size=n_stars)
    cos_theta = 1.0 - 2.0 * np.random.uniform(0.0, 1.0, size=n_stars)
    sin_theta = np.sqrt(1.0 - cos_theta**2)

    # calculate cartesian coordinates
    x = r * sin_theta * np.cos(phi)
    y = r * sin_theta * np.sin(phi)
    z = r * cos_theta

    # stack the vectors into a single array
    return np.stack([x, y, z], axis=1).astype(np.float32)

def check_bounds(positions, scale_factor):
    # check to make sure all the stars are within the expected radius range
    # the radius is set by the scale_factor
    distances = np.linalg.norm(positions, axis=1)
    out_of_bounds = distances > scale_factor
    num_out = np.sum(out_of_bounds)

    print(f"Total Stars: {len(positions)}")
    print(f"Stars within {scale_factor} units: {len(positions) - num_out}")
    print(f"Stars outside: {num_out}")
    
    if num_out > 0:
        print(f"Furthest star is at: {np.max(distances):.2f}")

def setup_star_masses(n_stars, system_mass):
    #    randomly generate masses for the stars then normalize them to sum to sys_mass
    random_masses_np = rng.uniform(low=0.000001, high=0.001, size=(n_stars,))
    return (random_masses_np / np.sum(random_masses_np)) * system_mass

def setup_star_radii(masses_np, scale_factor):

    # calculate star radii based on mass 
    return (masses_np**(1.0/3.0)) * scale_factor

def setup_star_colors(masses_np, n_stars):
    # color array for the stars, small stars are red, blue are hot
    min_mass = np.min(masses_np)
    max_mass = np.max(masses_np)

    colors_np = np.zeros((n_stars, 3), dtype=np.float32)

    for i in range(n_stars):
        t = (masses_np[i] - min_mass) / (max_mass - min_mass)
        colors_np[i] = [1.0 - t, 0.0, t]

    return colors_np

def generate_plummer_velocities(n_stars, star_masses, positions, grav, scale_factor):

    r = np.linalg.norm(positions, axis=1)

    # calculate the escape velocity at each radius
    m_total = np.sum(star_masses)
    v_esc = np.sqrt(2.0 * grav * m_total / np.sqrt(r**2 + scale_factor**2))

    # rejection sampling to find q for every star
    q_final = np.zeros(n_stars)
    found = np.zeros(n_stars, dtype=bool)

    while not np.all(found):
        missing = np.sum(~found)

        # pick random candidate q (0, 1) and a test value (0, 0.1)
        q_candidate = rng.uniform(0.0, 1.0, size=missing)
        test_value = rng.uniform(0.0, 0.1, size=missing)  

        # plummer distribution check
        probs = q_candidate**2 * (1.0 - q_candidate**2)**(3.5)

        # accept test value if below prob
        success = test_value < probs

        # store successful values
        indicies = np.where(~found)[0]
        q_final[indicies[success]] = q_candidate[success]
        found[indicies] = success

    # convert q back to velocity magnitude
    v_mag = q_final * v_esc

    # randomize direction of velocity
    phi = np.random.uniform(0.0, 2*np.pi, size=n_stars)
    costheta = 1.0 - 2.0 * np.random.uniform(0.0, 1.0, size=n_stars)
    sintheta = np.sqrt(1.0 - costheta**2)

    vx = v_mag * sintheta * np.cos(phi)
    vy = v_mag * sintheta * np.sin(phi)
    vz = v_mag * costheta

    # stack the vectors into a single array
    vel_np = np.stack([vx, vy, vz], axis=1).astype(np.float32)
    
    # center the momentum of the system by subtracting the mean velocity
    vel_np -= np.mean(vel_np, axis=0)
    
    return vel_np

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
              n_stars: int,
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

# NOTE: we have to pass the numpy arrays for the radii and colors since the renderer doesn't support warp arrays yet
def render(positions, star_radii_np, star_colors_np, scale_factor):
    
    # render the stars
    renderer.render_points(points=positions, 
                           name="stars", 
                           radius=star_radii_np,
                           colors=star_colors_np)
    
    # # frame the plummer sphere 
    # DOES NOT WORK RENDER_SPHERE HAS NO OPACITY 
    # visual_limit = scale_factor * 5.0
    # renderer.render_sphere(name="boundary",
    #                        pos=(0.0, 0.0, 0.0), 
    #                        rot=wp.quat_identity(),
    #                        radius=visual_limit, 
    #                        color=(1.0, 1.0, 1.0))
    renderer.end_frame()

def main():

    n_stars = 10_000
    scale_factor = 0.25
    grav = 1.0
    softening = 0.01
    softening_sq = softening * softening
    system_mass = 1.0
    dt = 0.0005 # time step for the integration default 0.0005

    # generate positions in a plummer sphere distribution
    pos_np = setup_plummer_positions(n_stars, scale_factor)

    # DEBUG: check to make sure all the stars are within the expected radius range
    check_bounds(pos_np, scale_factor)

    # give each star a mass, radius, and a color
    masses_np =  setup_star_masses(n_stars, system_mass)
    radii_np = setup_star_radii(masses_np, scale_factor)
    colors_np = setup_star_colors(masses_np, n_stars)

    # give each star an initial velocity based on the plummer distribution function
    vel_np = generate_plummer_velocities(n_stars, masses_np, pos_np, grav, scale_factor)
    
    # convert numpy arrays to warp arrays for rendering
    positions = wp.array(pos_np, dtype=wp.vec3)    
    star_masses = wp.array(masses_np.astype(np.float32), dtype=float)
    # star_radii = wp.array(radii_np, dtype=float)
    # star_colors = wp.array(colors_np, dtype=wp.vec3)
    velocities = wp.array(vel_np, dtype=wp.vec3)

    # accelerations of the stars
    accelerations = wp.array(np.full((n_stars, 3), 0.0), dtype=wp.vec3)

    # fire it up
    while renderer.is_running():
        # step 1 calculate half step and move the stars
        wp.launch(integrate, dim=(n_stars,), inputs=[positions, velocities, accelerations, dt])

        # step 2 compute gravity with the new positions and update the accelerations
        wp.launch(compute_gravity, dim=(n_stars,), inputs=[positions, accelerations, star_masses, n_stars, softening_sq, grav])

        # step 3 update the velocities with the new accelerations
        wp.launch(update_velocities, dim=(n_stars,), inputs=[velocities, accelerations, dt])

        wp.synchronize()  # wait for the kernels to finish before the next step

        # render the stars
        render(positions, radii_np, colors_np, scale_factor)

    renderer.clear()

if __name__ == "__main__":
    main()