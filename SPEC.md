# Gravitational Lensing Simulator

## Project Specification

## 1. Project Overview

Develop an interactive gravitational lensing simulator using Python and Streamlit.

The application must provide two functions, with different development priorities:

1. Forward Gravitational Lensing: Generate a lensed image from a supported background source configuration (including one or more manually configured point sources, a built-in synthetic source image, or a user-uploaded source image) and a user-defined foreground gravitational lens. This is the primary function and must be completed first.
2. Inverse Source Reconstruction: Reconstruct the background source from an existing lensed image which uploaded by the user when the foreground lens model and its parameters are known and set by the user. This is a secondary function and should be implemented after the Forward Lensing function is working.

The application must support three foreground mass configurations:

- Point Mass
- Multiple Point Masses
- Singular Isothermal Sphere (SIS)

The Point Mass and Multiple Point Masses configurations must use the same calculation framework. A single point mass is simply the special case with N = 1.

The application must also provide:

- A three-dimensional visualization of the observer, lens, source, light paths, and conceptual spatial-grid deformation.
- Two-dimensional gravitational potential contours.
- Three-dimensional gravitational potential surfaces.
- Validation tests for the physical calculations and image simulations.

The main priority is to produce a complete, functional web application in which users can configure the physical parameters, run simulations, and examine the results without modifying Python source code.

---

## 2. Main Application Requirements

The application must contain two separate sections.

### 2.1 Forward Gravitational Lensing

This is the primary function of the project.

The user should be able to:

1. Select or upload a background source.
2. Set the source position and distance.
3. Select a foreground mass model.
4. Configure the lens parameters.
5. Configure the output image field of view and resolution.
6. Run the gravitational lensing simulation.
7. Examine the resulting lensed image and physical visualizations.

The background source input must support the following options:

- A built-in point source, including the original single-point-source use case.
- One or more manually configured background point sources. Each point source has its own independently configurable transverse position, distance, and relative brightness; a single manually configured point source is also supported.
- Built-in synthetic source images.
- An image uploaded by the user.

The multiple manually configured point sources may be present simultaneously. They are background emitters, not foreground lens masses. Each may be placed at a different transverse position and a different distance along the line of sight. Their individual lensed brightness contributions must be combined into one final output image.

The existing built-in synthetic-image and uploaded-image workflows remain supported. Their source-image center, distance, and angular pixel scale retain the definitions in Section 6.

The foreground lens can be either:

- One or more individual point masses.
- An SIS mass distribution.

For point-mass configurations, users must be able to add and remove individual masses and configure each mass independently.

For SIS, users should configure the model parameters without adding individual point masses.

### 2.2 Inverse Source Reconstruction

This is a secondary function and should be implemented after the Forward Lensing function is completed and tested.

The user should be able to:

1. Upload an existing lensed image.
2. Select the foreground mass model.
3. Enter the corresponding lens parameters and distance parameters.
4. Specify the angular pixel scale or field of view of the uploaded lensed image.
5. Configure the source-plane reconstruction grid.
6. Run the reconstruction.
7. Examine the reconstructed source image and its coverage map.

The inverse reconstruction assumes that the foreground lens model and its parameters are already known.

It does not need to determine an unknown lens mass distribution and source image simultaneously.

The initial implementation should focus on basic source reconstruction. Advanced reconstruction algorithms and regularization are not required.

---

## 3. Physical Assumptions and Coordinate Convention

The numerical calculations must follow the weak-field, thin-lens, and small-deflection approximations.

The implementation should use the following assumptions:

- Weak gravitational fields.
- Thin-lens approximation.
- Small deflection angles.
- Geometric optics.
- Conservation of surface brightness.
- A single lens plane.
- No absorption or emission along the light path.

### 3.1 Global Spatial Coordinates

Use one consistent three-dimensional Cartesian coordinate system for the spatial configuration and physical positions.

- The observer is located at the origin: (0, 0, 0).
- The z-axis follows the observer-to-source line of sight.
- The positive z-direction points from the observer toward the source.
- The foreground lens plane is located at z = D_l.
- For a single background source, its source plane is located at z = D_s.
- For multiple manually configured background point sources, source j is located at z = D_{s,j}; different sources may therefore occupy different planes perpendicular to the line of sight.
- The x and y axes describe transverse positions on these planes.

The foreground lens is located between the observer and every background source. All foreground mass components remain on the same lens plane. Multiple source distances do not introduce additional lens planes.

For a point-mass component:

r_i = (x_i, y_i, D_l)

For the center of a single source image:

r_s = (x_s, y_s, D_s)

For manually configured background point source j:

r_{s,j} = (x_{s,j}, y_{s,j}, D_{s,j})

Here:

- x and y represent transverse physical positions.
- D_l and D_s represent distances along the z-axis measured from the observer.

The user must be able to configure transverse positions independently of the distances along the z-axis.

For example, a point mass can be located at (x_i, y_i, D_l), where x_i and y_i are not necessarily zero. Similarly, a single source-image center can be located at (x_s, y_s, D_s), and each manually configured point source j can be located at (x_{s,j}, y_{s,j}, D_{s,j}).

The lens and sources do not have to lie on the optical axis. Multiple manually configured sources may have different transverse positions and different line-of-sight distances.

The user should be able to enter transverse positions and distances using convenient physical units, such as meters, kilometers, or light-years. Convert all quantities to consistent SI units internally before performing physical calculations.

The same global spatial coordinate convention must be used throughout the application.

### 3.2 Distance Parameters

For this project, adopt a simplified Euclidean physical-distance model rather than a cosmological angular-diameter-distance model.

Define:

- D_l: observer-to-lens distance along the z-axis. There is one shared D_l because the foreground mass distribution occupies a single lens plane.
- D_s: observer-to-source distance along the z-axis for a single source image or a single-source calculation.
- D_ls: lens-to-source distance along the z-axis for a single source image or a single-source calculation.
- D_{s,j}: observer-to-source distance along the z-axis for manually configured background point source j.
- D_{ls,j}: lens-to-source distance along the z-axis for manually configured background point source j.

For a single source:

D_ls = D_s - D_l

For each manually configured point source j:

D_{ls,j} = D_{s,j} - D_l

The physical configuration must satisfy:

0 < D_l < D_s

for a single source, and:

0 < D_l < D_{s,j}

for every manually configured point source j.

D_l, D_s, D_ls, D_{s,j}, and D_{ls,j} must use the same physical distance unit. Each D_{ls,j} must be calculated automatically from its own D_{s,j} and the shared D_l; it must not be independently entered by the user.

This project does not include cosmological redshift-distance relations or cosmological angular-diameter distances.

The user interface must make the distance definitions clear and prevent invalid configurations, such as a source located in front of the lens.

### 3.3 Angular and Physical Coordinates

The physical transverse position on the lens plane and the corresponding image-plane angular coordinate are related by the small-angle approximation:

ξ = D_l θ

where:

- ξ = (ξ_x, ξ_y) is the physical two-dimensional position on the lens plane, measured relative to the optical axis.
- θ = (θ_x, θ_y) is the image-plane angular coordinate in radians.

For a single source, the lens equation is:

β = θ - (D_ls / D_s) α_hat(D_l θ)

For manually configured background point source j, evaluate the source-plane coordinate using that source's own distance:

β_j = θ - (D_{ls,j} / D_{s,j}) α_hat(D_l θ)

The deflection field is evaluated on the same foreground lens plane at z = D_l. The distance ratio is source-dependent; do not use one shared source distance for sources at different distances.

where:

- β = (β_x, β_y) is the source-plane angular coordinate relative to the optical axis.
- θ = (θ_x, θ_y) is the image-plane angular coordinate.
- α_hat is the physical deflection-angle vector.

The physical transverse position of a lens component must be expressed in the same global transverse coordinate system as ξ.

For example:

ξ_i = (x_i, y_i)

The deflection calculation must use the displacement between the ray position and the lens position:

ξ - ξ_i

For a single source image, the source center angular position is:

β_s ≈ (x_s / D_s, y_s / D_s)

For manually configured point source j, its angular position is:

β_{s,j} ≈ (x_{s,j} / D_{s,j}, y_{s,j} / D_{s,j})

All angular coordinates used in physical calculations must be expressed in radians.

The implementation must clearly distinguish:

- Global physical coordinates (x, y, z).
- Physical transverse coordinates on the lens plane (ξ).
- Angular coordinates (θ, β).
- Image pixel coordinates (column, row).

### 3.4 Deflection Convention

Use the following convention throughout the project:

The deflection vector α_hat points radially outward from the lens center toward the light ray.

The actual photon bending is in the opposite direction, toward the lens.

The lens equation must therefore subtract the deflection vector:

β = θ - (D_ls / D_s) α_hat(D_l θ)

This convention must be consistent across all mass models and visualizations.

### 3.5 Surface Brightness Conservation

Gravitational lensing conserves surface brightness under the adopted assumptions.

I_image(θ) = I_source(β)

The forward simulation must therefore map image-plane coordinates to source-plane coordinates and sample the corresponding source brightness.

Magnification changes the apparent area and total flux, but not the surface brightness.

For multiple manually configured background point sources, calculate the lensed contribution of each source using its own source distance and position, then add the individual brightness contributions at corresponding output image pixels to form one final lensed image. The relative brightness parameter defined in Section 6.1 scales the input brightness contribution of that source; it is a normalized input-brightness factor, not a physical luminosity or a lensing magnification. Do not apply an additional magnification factor to surface brightness. Do not clip the summed image to the single-source input range, because overlapping source contributions may produce a sum greater than the reference maximum.

### 3.6 User Input Units and Internal Units

The user interface should use the following units for physical parameter inputs:

- Mass: Solar masses (\(M_\odot\)).
- Distances (\(D_l\), \(D_s\), \(D_{ls}\), \(D_{s,j}\), and \(D_{ls,j}\)): Light-years (ly).
- Transverse positions (\(x\), \(y\), \(x_i\), \(y_i\), \(x_s\), \(y_s\), \(x_{s,j}\), and \(y_{s,j}\)): Light-years (ly).
- Velocity dispersion (\(\sigma_v\), for the SIS model): Kilometers per second (km/s).

All physical quantities must be converted to SI units before entering the physics calculations:

- Mass: Kilograms (kg).
- Distance and position: Meters (m).
- Velocity: Meters per second (m/s).

The physics engine must perform all physical calculations using SI units internally.

Unit conversions must be centralized in a dedicated utility module rather than implemented separately in individual mass models.

Angular quantities must be represented internally in radians. The user interface may display angular quantities in more convenient units, such as arcseconds, with appropriate conversions.

The displayed input units must be clearly indicated in the user interface.

---

## 4. Foreground Mass Models

The application must support the following three configurations.

### 4.1 Point-Mass Model

Implement a general point-mass model containing N point masses on the same lens plane.

- N = 1 represents a single Point Mass.
- N > 1 represents Multiple Point Masses.

Each point mass has:

- Mass M_i.
- Transverse position (x_i, y_i).
- Lens distance D_l.

All point masses must share the same lens plane and lens distance, consistent with the single-plane thin-lens approximation.

The implementation must allow the user to add and remove point masses through the interface.

#### Gravitational Potential

For one point mass:

Φ(r) = -GM / |r - r_l|

For N point masses:

Φ_total(r) = -Σ_(i=1)^N GM_i / |r - r_i|

where:

- G is the gravitational constant.
- M_i is the mass of the i-th point mass.
- r_i is the three-dimensional global position of the i-th point mass.
- r is the global position at which the potential is evaluated.

The total potential must be calculated by summing the contributions of all point masses.

#### Deflection Angle

For one point mass:

α_hat(ξ) = (4GM / c²) (ξ - ξ_l) / |ξ - ξ_l|²

For N point masses:

α_hat_total(ξ) = Σ_(i=1)^N (4GM_i / c²) (ξ - ξ_i) / |ξ - ξ_i|²

where:

- ξ is the physical transverse position of the light ray on the lens plane.
- ξ_i is the physical transverse position of the i-th point mass.

The total deflection vector is the vector sum of the individual deflection vectors.

The same calculation framework must be used for both N = 1 and N > 1. Do not implement separate duplicated physical calculation modules for Point Mass and Multiple Point Masses.

#### Einstein Radius

For a single point mass:

θ_E = sqrt[(4GM / c²) D_ls / (D_l D_s)]

This expression is required for analytical validation.

### 4.2 Singular Isothermal Sphere (SIS)

Implement the Singular Isothermal Sphere as a separate continuous mass distribution.

Parameters:

- Velocity dispersion σ_v.
- Transverse lens-center position (x_l, y_l).
- Lens distance D_l.

The source distance is supplied by the source configuration, not by the SIS mass model. For a single source, calculate D_ls = D_s - D_l. For manually configured point source j, calculate D_{ls,j} = D_{s,j} - D_l. The same SIS deflection field on the lens plane is evaluated with the appropriate source-dependent distance ratio in the lens equation.

Density profile:

ρ(r) = σ_v² / (2πGr²)

Gravitational potential:

Φ(r) = 2σ_v² ln(r / r_0) + C

Here, r is the three-dimensional radial distance measured from the SIS center, not the distance from the observer.

For an SIS centered at:

r_l = (x_l, y_l, D_l)

the radial distance at a general global position r is:

r = |r - r_l|

On the lens plane z = D_l:

r = sqrt[(x - x_l)² + (y - y_l)²]

where x and y are global transverse coordinates on the lens plane.

The deflection angle magnitude is:

|α_hat| = 4π(σ_v / c)²

For a lens centered at ξ_l, the deflection vector is:

α_hat(ξ) = 4π(σ_v / c)² (ξ - ξ_l) / |ξ - ξ_l|

The vector follows the deflection convention defined in Section 3.4.

The SIS model must calculate and visualize its own gravitational potential. Do not reuse the point-mass potential.

### 4.3 Common Mass Model Interface

The mass models should provide a consistent interface for:

- Calculating gravitational potential.
- Calculating deflection angles.
- Returning model parameters.
- Validating model parameters.

The forward simulation, inverse reconstruction, and visualization modules must use this common interface.

The simulation code must not contain duplicated physical equations for individual mass models.

---

## 5. Physical Calculations

Implement the physical calculations independently of the user interface.

### 5.1 Gravitational Potential

Calculate the gravitational potential according to the selected mass model.

For the point-mass model, sum the potential contributions from all point masses.

For the SIS model, use its corresponding logarithmic potential.

For potential visualization, evaluate the potential on the lens plane:

z = D_l

Therefore, the visualization represents:

Φ(x, y, D_l)

The potential visualization must update when the user changes the mass model or its parameters.

Provide:

- A two-dimensional potential contour plot.
- A three-dimensional potential surface plot.

The three-dimensional potential surface represents the graph of Φ(x, y, D_l) over the lens plane. It is a visualization of gravitational potential, not a literal embedding diagram of curved spacetime.

The singularity at the center of a point mass or SIS must be handled numerically when plotting. A small plotting cutoff or masked region may be used, but this must not be interpreted as a physical modification of the mass model.

For multiple point masses, display the combined potential of all components.

### 5.2 Deflection Angle

Calculate the physical deflection vector for positions on the lens plane.

The general physical definition is:

α_hat(ξ) = (2 / c²) ∫[-∞,+∞] ∇_⊥Φ(ξ,z) dz

Use the analytical expressions defined in Section 4 for the Point-Mass Model and SIS.

The implementation must:

- Support vectorized NumPy calculations.
- Return two-dimensional deflection vectors.
- Follow the sign convention in Section 3.4.
- Handle singularities numerically.
- Avoid division by zero.

A numerical cutoff or mask may be used to handle singular positions, but must not be interpreted as a physical modification of the mass model.

### 5.3 Gravitational Lens Equation

Implement the single-source lens equation:

β = θ - (D_ls / D_s) α_hat(D_l θ)

For each manually configured background point source j, also support:

β_j = θ - (D_{ls,j} / D_{s,j}) α_hat(D_l θ)

The physical deflection vector must be calculated using the selected mass model. The foreground deflection field and D_l are shared, while the distance ratio is evaluated separately for each source using its own D_{s,j} and D_{ls,j}. Preserve the existing single-source calculation interface and behavior.

For multiple point masses, use the total deflection vector.

The image-plane angular coordinate must first be converted to its physical lens-plane position before evaluating the deflection angle.

The lens-center transverse position must be accounted for in the deflection calculation.

Keep angular coordinates and physical lens-plane coordinates clearly separated in the implementation.

### 5.4 Point-Mass Analytical Solutions

For a point source and a single point-mass lens, the one-dimensional lens equation in lens-centered angular coordinates has two image solutions:

θ_± = 1/2 [β ± sqrt(β² + 4θ_E²)]

Use these analytical solutions for validation.

This analytical expression is for a single point mass with its lens center at the origin of the lens-centered angular coordinate system. It should not be applied directly to arbitrary global coordinates without first accounting for the lens position.

For perfect alignment, the expected image is an Einstein ring with radius θ_E.

---

## 6. Source Image Input and Pixel Coordinates

### 6.1 Source Input

The forward simulation must support these source input modes:

1. A built-in point source or one or more manually configured background point sources. The original single-point-source use case must remain available; a single manually configured point source is also supported.
2. Built-in synthetic source images.
3. User-uploaded source images.

For the manually configured multiple-point-source mode:

- The user must be able to add and remove point sources dynamically.
- Each point source j must have independently configurable transverse position (x_{s,j}, y_{s,j}) and observer-to-source distance D_{s,j}.
- Each point source j must have an independently configurable relative brightness b_j in the range 0 ≤ b_j ≤ 1.
- b_j = 1 represents the normalized reference maximum input brightness; b_j = 0 represents no emission; intermediate values represent fractions of that reference input brightness.
- Relative brightness is an input brightness scaling factor, not physical luminosity, flux, or lensing magnification.
- Each source must be validated to lie behind the shared foreground lens plane: D_{s,j} > D_l.
- Sources may have different transverse positions and different distances along the line of sight, and may be present simultaneously.
- Their individual lensed brightness contributions must be combined into one final output lensed image.

These manually configured point sources are background emitters and must not be treated as foreground point-mass lens components. The existing foreground mass-model controls remain separate.

The built-in synthetic source-image and user-uploaded source-image modes retain their existing single-image source center, source distance, and angular pixel-scale configuration described below. Do not require a separate distance for every pixel or bright spot within these source images.

Built-in synthetic sources may include:

- Point source.
- Circular source.
- Elliptical source.
- Multiple bright spots.
- Simple galaxy-like source.

Support PNG and JPEG images. TIFF may also be supported if convenient.

The user must be able to specify:

- Source center transverse position (x_s, y_s).
- Source distance D_s.
- Source image angular size or angular pixel scale.

For an uploaded image, provide a way to configure its angular size or pixel scale.

The source center position and the source image's pixel coordinates must be treated separately. The source center determines the image's position in the global coordinate system, while the pixel scale determines the angular size represented by each pixel.

### 6.2 Pixel Coordinate Transformation

Define a consistent transformation between image pixel coordinates and angular coordinates.

The implementation must account for:

- Image width and height.
- Image center.
- Pixel scale.
- Source center position.
- Coordinate orientation.

Use the following image-coordinate convention:

- The x-axis increases to the right.
- The y-axis increases upward in physical and angular coordinates.
- Image columns increase to the right.
- Image rows increase downward.

For an image with width W and height H, define the image center as:

c_0 = (W - 1) / 2

r_0 = (H - 1) / 2

For a source image with angular pixel scales s_x and s_y, the angular coordinates of a source pixel are:

β_x = β_s,x + (column - c_0) s_x

β_y = β_s,y - (row - r_0) s_y

where:

- β_s = (β_s,x, β_s,y) is the angular position of the source-image center.
- s_x and s_y are angular pixel scales in radians per pixel.

The source center angular position is:

β_s ≈ (x_s / D_s, y_s / D_s)

The same coordinate orientation must be used throughout the application.

The pixel-to-angular transformation must be implemented separately from the gravitational lens equation.

### 6.3 Image Sampling

Represent source images as two-dimensional brightness arrays.

Use bilinear interpolation as the initial required interpolation method.

Coordinates outside the source image boundaries must be handled consistently. Use a documented boundary policy, such as assigning zero brightness outside the image.

Preserve the source image's brightness information when performing interpolation.

---

## 7. Forward Gravitational Lensing Simulation

This is the primary simulation function and must receive the highest development priority.

### 7.1 Objective

Generate a lensed image from one of the supported background source configurations (a single or multiple manually configured point sources, a built-in synthetic source image, or a user-uploaded source image), together with:

- A selected foreground mass model.
- Lens parameters.
- Source and lens distance parameters. In multiple manually configured point-source mode, each source has its own source distance and corresponding lens-to-source distance.
- Output image field of view.
- Output image resolution.

When multiple manually configured point sources are selected, all source contributions must be rendered into one combined output lensed image.

The forward simulation must not require an existing lensed image as input.

### 7.2 Image-Plane Grid and Resolution

The output lensed image must be generated on a two-dimensional image-plane pixel grid.

The user must be able to configure:

- Output image width and height, or a square image resolution.
- Image-plane field of view (FOV).
- The corresponding angular pixel scale.

For a square output image with N × N pixels and angular field of view FOV:

s_θ = FOV / N

where s_θ is the angular pixel scale in radians per pixel.

For each output pixel:

θ_x = (column - c_0) s_θ

θ_y = -(row - r_0) s_θ

where:

c_0 = (N - 1) / 2

r_0 = (N - 1) / 2

The image-plane grid is centered on the optical axis by default.

The implementation may support separate horizontal and vertical field-of-view values if needed.

The output resolution controls the number of sampling points used in the image-plane calculation. Increasing the resolution provides finer spatial sampling but also increases memory use and computation time.

Recommended resolution options:

- 512 × 512.
- 1024 × 1024.
- 2048 × 2048.
- 4096 × 4096 as an optional advanced setting if performance allows.

Use 1024 × 1024 as the default output resolution.

The implementation should allow the resolution to be changed without modifying the physical calculations.

Do not require a resolution of 10000 × 10000 for the initial implementation.

The image field of view and resolution must be independent settings. Changing the resolution should change the sampling scale, not the physical field of view.

### 7.3 Backward Mapping

Use backward mapping for image generation.

For a single source image, use the following procedure:

1. Define the output image-plane pixel grid.
2. Convert output pixel positions into angular coordinates θ.
3. Convert θ into physical transverse positions on the lens plane: ξ = D_l θ.
4. Calculate the physical deflection angle at each position using the selected mass model.
5. Apply the single-source gravitational lens equation to obtain the corresponding source-plane coordinates β.
6. Convert β into source image pixel coordinates using the source image's angular pixel scale and center position.
7. Use bilinear interpolation to sample the source brightness.
8. Assign the sampled brightness to the corresponding output image pixel.
9. Repeat over the entire output image grid.

For multiple manually configured background point sources, use the following procedure:

1. Define the output image-plane pixel grid and calculate the physical deflection field on the shared lens plane.
2. Initialize one output brightness array to zero.
3. For each source j, calculate D_{ls,j} = D_{s,j} - D_l and validate D_{s,j} > D_l.
4. Apply that source's lens equation, β_j = θ - (D_{ls,j}/D_{s,j}) α_hat(D_l θ), using its own source distance and transverse position.
5. Evaluate the source's point-source brightness contribution on the mapped source-plane coordinates. The point-source profile is centered at that source's angular position β_{s,j}; use a documented numerical point-source representation.
6. Multiply that source's sampled brightness contribution by its relative brightness b_j and add it to the output brightness array.
7. Repeat for every configured source.

The final output is one image containing the sum of all individual lensed source brightness contributions. Do not combine sources at different distances into a single common source plane or apply only one shared source-distance ratio. The same foreground lens model and lens distance are used for every source.

The numerical representation of an ideal point source must be documented (for example, a defined finite pixel/deposition profile); it must not be assigned an arbitrary physical source size. The chosen numerical representation must be applied consistently and must not be confused with the source's relative brightness.

### 7.4 Numerical Requirements

- Use vectorized NumPy operations wherever practical.
- Avoid unnecessary Python loops over individual pixels.
- Handle coordinates outside the source image.
- Handle lens singularities numerically.
- Keep physical coordinate transformations separate from image interpolation.
- Document the output field of view and pixel scale.
- Allow the user to change the output resolution.
- Avoid unnecessarily large intermediate arrays when possible.

### 7.5 Forward Simulation Outputs

Return:

- Lensed image array. For multiple manually configured point sources, this is the combined image containing the summed contributions from all configured sources.
- Relevant coordinate grids or mapping information when needed.
- Simulation parameters and metadata, including the individual source positions, distances, and relative brightness values when multiple point sources are used.

The simulation function must be usable independently of Streamlit.

All three mass models must work with the forward simulation.

---

## 8. Inverse Source Reconstruction

This is a secondary function. Implement it after the Forward Lensing function and its validation tests are working.

### 8.1 Objective

Reconstruct the background source image from an uploaded lensed image when the foreground lens model and its parameters are known.

This must be implemented as a separate function from forward lensing.

The original source image is not required as input.

### 8.2 Reconstruction Method

Use the known lens equation to map image-plane pixels back to source-plane coordinates.

The procedure is:

1. Load the uploaded lensed image.
2. Read or configure its angular pixel scale or field of view.
3. Define a source-plane reconstruction grid.
4. Convert lensed-image pixel positions into image-plane angular coordinates.
5. Calculate the deflection angle using the selected mass model.
6. Apply the lens equation to obtain source-plane coordinates.
7. Map the corresponding image brightness onto the source-plane reconstruction grid.
8. Combine contributions from multiple image-plane pixels that map to the same source-plane region.
9. Generate the reconstructed source image.
10. Generate a source-plane coverage map.

Use a suitable interpolation or accumulation method to handle non-integer coordinates.

When multiple image-plane pixels contribute to the same source-plane region, combine their brightness values using an appropriate averaging method rather than simply summing them. This is necessary to preserve surface brightness.

### 8.3 Reconstruction Outputs

Return:

- Reconstructed source image.
- Source-plane coverage map.
- Relevant coordinate mapping information.
- Reconstruction error metrics when the original synthetic source is available for comparison.

The coverage map must indicate which source-plane pixels receive contributions from the available lensed image.

Uncovered source regions must be clearly distinguished from successfully reconstructed regions.

### 8.4 Reconstruction Limitations

The reconstruction is not expected to recover source regions that are not covered by the lens mapping.

Document:

- Incomplete source-plane coverage.
- Finite image resolution.
- Interpolation errors.
- Possible differences between multiple image contributions.

The initial implementation does not need advanced regularization or blind source reconstruction algorithms.

The long-term target is to support all three mass models in inverse reconstruction, but this must not delay or compromise the primary Forward Lensing function.

---

## 9. Visualization Requirements

The application must provide visualizations of the physical configuration and numerical results.

### 9.1 Three-Dimensional Spatial Configuration

Provide an interactive three-dimensional visualization showing:

- Observer at the origin.
- Lens plane.
- Foreground lens position or mass distribution.
- Source plane or planes, as applicable.
- Background source position or positions. In multiple manually configured point-source mode, show every source at its own transverse position and z = D_{s,j}.
- Light paths corresponding to the configured source or sources.

The visualization must use the global spatial coordinate convention defined in Section 3.1.

The user should be able to rotate and zoom the visualization.

The spatial configuration should update when the user changes the source or lens parameters. In multiple manually configured point-source mode, it must show all configured sources at their individual positions and distances, rather than placing them on one shared source plane.

The light paths should illustrate the bending of light near the lens plane. They may be represented schematically using the calculated deflection angles; a full numerical integration of photon trajectories is not required.

The actual photon bending is toward the lens, opposite to the direction of α_hat.

Also provide a conceptual visualization of the spatial grid deformation caused by the gravitational field.

The weak-field spatial metric is:

dℓ² = (1 - 2Φ/c²)(dx² + dy² + dz²)

The grid deformation should be based on this spatial metric or the gravitational potential, with an adjustable visualization scale if necessary.

This is an illustrative representation only. It must not be presented as a unique or literal embedding of curved spacetime.

The spatial-grid visualization is separate from the gravitational potential surface plot.

### 9.2 Gravitational Potential Visualization

Provide:

1. Two-dimensional potential contour plot.
2. Three-dimensional potential surface plot.

Both plots must display the potential on the lens plane and update according to the selected mass model.

For multiple point masses, visualize the combined potential.

The potential surface must be clearly distinguished from the three-dimensional spatial configuration.

### 9.3 Image Visualization

For forward simulation, display:

- The original source image for built-in synthetic-image and uploaded-image modes, or the configured positions and relative brightnesses for manually configured point sources.
- Simulated lensed image. For multiple manually configured point sources, display the combined image containing all source contributions.

For inverse reconstruction, display:

- Uploaded lensed image.
- Reconstructed source image.
- Source-plane coverage map.

Use appropriate labels and consistent image display settings.

### 9.4 Visualization Libraries

Use suitable Python visualization libraries:

- Matplotlib for two-dimensional scientific plots.
- Plotly for interactive three-dimensional visualizations.

Visualization modules must receive calculated data rather than duplicate physical calculations.

---

## 10. Streamlit User Interface

The final application must use Streamlit.

The interface is a required part of the project, not an optional extension.

### 10.1 Overall Layout

Organize the application into two main sections:

1. Forward Gravitational Lensing.
2. Inverse Source Reconstruction.

The Forward Lensing section must appear first and receive the main interface emphasis.

Within each section, use a clear layout with:

- Input controls on the right.
- Visualizations and results on the left.

The interface should be intuitive and should not display unrelated parameters or plots together.

### 10.2 Forward Lensing Interface

The Forward Gravitational Lensing section must provide the following controls.

**Background Source**

Provide source input modes for:

- A built-in point source.
- Manually configured background point sources (multiple sources may be present simultaneously; a single manually configured source is also supported).
- Built-in synthetic source images.
- User-uploaded source images.

For manually configured background point sources:

- Allow the user to add and remove sources dynamically.
- For each source j, configure its transverse position (x_{s,j}, y_{s,j}).
- For each source j, configure its observer-to-source distance D_{s,j} independently.
- For each source j, configure its relative brightness b_j independently, with 0 ≤ b_j ≤ 1. Explain that 1 is the normalized reference maximum input brightness, 0 means no emission, and intermediate values are fractions of the reference input brightness. This parameter is not physical luminosity.
- Display or calculate D_{ls,j} = D_{s,j} - D_l automatically for each source.
- Validate that every source is behind the foreground lens plane.

For built-in synthetic source images and uploaded source images, retain the existing controls:

- Configure the source-image center transverse position (x_s, y_s).
- Configure the source distance D_s.
- Configure angular size or pixel scale for uploaded images.

Do not apply the per-source point-source distance controls to individual pixels or bright spots in a synthetic or uploaded source image.

**Foreground Lens**

Allow the user to select:

- Point Mass.
- Multiple Point Masses.
- SIS.

For Point Mass and Multiple Point Masses:

- Add or remove point-mass components.
- Set the mass of each component.
- Set the transverse position (x_i, y_i) of each component.
- Set the lens distance D_l.

For SIS:

- Set velocity dispersion.
- Set lens-center transverse position (x_l, y_l).
- Set lens distance D_l.

**Distance Parameters**

Provide one shared foreground lens distance D_l.

For a single synthetic or uploaded source image, provide D_s and calculate D_ls = D_s - D_l automatically.

For multiple manually configured point sources, provide an independent D_{s,j} for every source and calculate D_{ls,j} = D_{s,j} - D_l automatically for each one.

Make the meaning and reference point of each distance clear in the interface. Validate that every source distance is greater than D_l.

**Simulation Settings**

Allow the user to configure:

- Output image resolution.
- Image-plane field of view.
- Corresponding angular pixel scale.
- Other essential numerical settings.

The default output resolution should be 1024 × 1024.

Provide selectable resolution options of 512 × 512, 1024 × 1024, and 2048 × 2048. A 4096 × 4096 option may be provided if performance allows.

**Execution**

Provide a clear button to run the forward simulation.

### 10.3 Forward Lensing Results

Before running the simulation, the left side should show the three-dimensional spatial configuration based on the current input parameters. In multiple manually configured point-source mode, the visualization must show every source at its own configured transverse position and distance, together with the shared foreground lens plane.

After the user runs the simulation, display:

1. Updated three-dimensional spatial configuration.
2. Gravitational potential contour plot.
3. Three-dimensional gravitational potential surface.
4. Original source image, or the configured source positions and relative brightnesses for manually configured point-source mode.
5. Simulated lensed image. In multiple manually configured point-source mode, display the single combined lensed image containing the contributions from all configured sources.

The potential plots and lensed image must correspond to the currently selected mass model and parameters.

### 10.4 Inverse Reconstruction Interface

Provide a separate section below the forward simulation section.

The user must be able to:

- Upload an existing lensed image.
- Select Point Mass, Multiple Point Masses, or SIS.
- Enter the corresponding lens parameters.
- Enter D_l and D_s.
- Configure the angular pixel scale or field of view of the uploaded lensed image.
- Configure the source-plane reconstruction resolution and field of view.
- Run the reconstruction.

The lens parameter inputs should follow the same definitions and conventions as the forward simulation.

### 10.5 Inverse Reconstruction Results

Display:

1. Three-dimensional spatial configuration.
2. Gravitational potential contour plot.
3. Three-dimensional gravitational potential surface.
4. Uploaded lensed image.
5. Reconstructed source image.
6. Source-plane coverage map.

The interface should clearly distinguish the uploaded lensed image from the reconstructed source image.

### 10.6 Interface Behavior

- Users must not need to edit Python source code to change simulation parameters.
- Validate inputs before running calculations.
- Display useful error messages for invalid inputs.
- Preserve input settings when users execute simulations.
- Avoid rerunning expensive calculations unnecessarily when unrelated interface elements change.
- Use clear labels and physical units for all parameters.
- Display the selected output resolution and field of view clearly.

---

## 11. Validation and Testing

Validation is required to demonstrate that the physical calculations and numerical simulations work correctly.

Use pytest for automated tests.

Expected values must be calculated independently from the functions being tested. Tests must not simply compare a function's output with another call to the same implementation.

### 11.1 Gravitational Potential

For a point mass, compare the calculated potential with:

Φ = -GM/r

Check the expected inverse-distance dependence.

For multiple point masses, verify that the total potential equals the sum of the individual potential contributions.

For SIS, verify the implemented logarithmic potential.

### 11.2 Deflection Angle

For a point mass, compare the calculated deflection magnitude with:

|α_hat| = 4GM/(bc²)

Test that:

- Doubling the mass doubles the deflection magnitude.
- Doubling the impact parameter halves the deflection magnitude.
- The vector follows the convention defined in Section 3.4.

For multiple point masses, verify that the total deflection is the vector sum of the individual contributions.

For SIS, verify the analytical deflection magnitude:

|α_hat| = 4π(σ_v/c)²

### 11.3 Einstein Radius

Compare the calculated Einstein radius with:

θ_E = sqrt[(4GM/c²)D_ls/(D_lD_s)]

For perfect alignment, verify that the simulated ring radius is consistent with the theoretical value within a documented numerical tolerance.

The analytical lens equation should be tested directly. The visual Einstein ring test is supplementary because finite pixel resolution and interpolation can affect the appearance of the ring.

### 11.4 Multiple Image Solutions

For an off-axis point source and a single point-mass lens, compare the simulated image positions with:

θ_± = 1/2 [β ± sqrt(β² + 4θ_E²)]

Use lens-centered angular coordinates for this analytical comparison.

### 11.5 Forward Simulation

Test that:

- Zero lens mass produces no deflection.
- Increasing lens mass increases deflection.
- Increasing impact parameter decreases deflection.
- A centered lens produces the expected circular symmetry.
- Source brightness is sampled correctly.
- Output image dimensions match the selected resolution.
- Pixel and angular coordinate transformations are consistent.
- Changing output resolution changes sampling density without changing the specified field of view.
- Lens and source transverse positions are handled consistently.
- Each manually configured point source uses its own source distance in the lens equation.
- Each source satisfies D_{s,j} > D_l and has D_{ls,j} calculated from its own distance.
- Changing one source's distance changes that source's lens mapping without changing the configured distances of other sources.
- Relative brightness values of 0, an intermediate value, and 1 scale the corresponding source contribution as defined.
- Multiple source contributions are added into one output image, including when their lensed images overlap.
- A zero-brightness source contributes no brightness to the final image.
- The multiple-source calculation does not use one shared source-distance ratio for sources at different distances.

Test the forward simulation with all three foreground mass models. Include multiple manually configured point-source cases with distinct source distances for each mass model.

### 11.6 Inverse Reconstruction

Use synthetic source images for which the original source is known.

Generate lensed images using the forward simulator, then reconstruct the source using the known lens parameters.

Compare the reconstructed source with the original source over regions covered by the lens mapping.

Use suitable metrics such as:

- Mean Absolute Error (MAE).
- Root Mean Square Error (RMSE).

Do not evaluate uncovered source regions as if they were successfully reconstructed.

Test the reconstruction with all three mass models when the inverse implementation is available.

### 11.7 Test Execution

All automated tests must be runnable using:

pytest

The agent must report:

- Tests that were implemented.
- Tests that passed.
- Tests that failed.
- Any remaining known limitations.

Do not silently skip failed tests.

Forward Lensing tests must be completed before spending significant development time on inverse reconstruction.

---

## 12. Software Architecture

Use a modular architecture that separates physical calculations, simulations, visualizations, and the user interface.

A suggested project structure is:

```text
Gravitational_Lensing/
│
├── spec.md
├── README.md
├── requirements.txt
├── app.py
│
├── physics/
│   ├── __init__.py
│   ├── potential.py
│   ├── deflection.py
│   ├── lens_equation.py
│   └── mass_models/
│       ├── __init__.py
│       ├── base.py
│       ├── point_mass.py
│       └── sis.py
│
├── simulation/
│   ├── __init__.py
│   ├── forward.py
│   ├── reconstruction.py
│   ├── ray_mapping.py
│   └── image_coordinates.py
│
├── visualization/
│   ├── __init__.py
│   ├── potential_plot.py
│   ├── scene_3d.py
│   └── image_plot.py
│
├── interface/
│   ├── __init__.py
│   └── components/
│
├── tests/
│   ├── test_potential.py
│   ├── test_deflection.py
│   ├── test_lens_equation.py
│   ├── test_forward.py
│   └── test_reconstruction.py
│
└── assets/
    └── test_sources/
```

The agent may modify the structure when necessary, but should preserve the separation of responsibilities.

### 12.1 Architecture Rules

- Physics modules must not depend on Streamlit.
- Simulation modules must not contain UI-specific code.
- Visualization modules must receive calculated data rather than duplicate physical calculations.
- The interface must call functions from the physics, simulation, and visualization modules.
- Shared coordinate transformations and unit conversions must be implemented consistently.
- Avoid unnecessary duplicated code.
- Use clear function names, docstrings, and type hints where appropriate.
- Use NumPy for numerical calculations.
- Use pytest for automated testing.
- Use Streamlit for the application interface.

---

## 13. Development Priorities

The agent should develop the project in stages while ensuring that the final application includes the required features.

Forward Lensing is the primary objective. Inverse reconstruction must not delay the completion of Forward Lensing.

The recommended order is:

### Phase 1: Project Setup

- Inspect the existing project directory before creating or modifying files.
- Set up the Python environment and dependencies.
- Create the project structure.
- Confirm that the application can run.

### Phase 2: Physical Calculations

- Implement the common mass model interface.
- Implement the Point-Mass Model for N = 1 and N > 1.
- Implement SIS.
- Implement gravitational potential.
- Implement deflection angles.
- Implement the gravitational lens equation.
- Implement the Einstein radius.
- Write and run the corresponding tests.

### Phase 3: Forward Lensing

- Implement image coordinate transformations.
- Implement image-plane grid generation.
- Implement source pixel coordinate transformations.
- Implement backward mapping.
- Implement bilinear interpolation.
- Generate lensed images.
- Support configurable output resolution and field of view.
- Test the forward simulation with all three mass models.

### Phase 4: Visualizations

- Implement two-dimensional potential contours.
- Implement three-dimensional potential surfaces.
- Implement the three-dimensional spatial configuration.
- Display the observer, lens, source, and light paths.
- Implement the conceptual spatial-grid deformation.
- Implement image comparison displays.

### Phase 5: Streamlit Forward Lensing Application

- Implement the Forward Gravitational Lensing section.
- Implement source upload and built-in source selection.
- Implement foreground mass model selection and parameter controls.
- Implement the three-dimensional spatial configuration display.
- Integrate forward simulation and potential visualizations.
- Implement output resolution and field-of-view controls.
- Ensure that the complete Forward Lensing workflow works through the web interface.

### Phase 6: Inverse Reconstruction

- Implement image-to-source mapping.
- Implement source-plane accumulation and averaging.
- Generate reconstructed source images.
- Generate coverage maps.
- Test reconstruction using synthetic images and known lens parameters.
- Integrate the separate Inverse Source Reconstruction section into Streamlit.

This phase should begin only after the main Forward Lensing functionality is working.

### Phase 7: Integration and Final Testing

- Run the complete test suite.
- Verify all required features.
- Fix integration issues.
- Test the complete application through its user interface.
- Update README.md.
- Document limitations and assumptions.
- Prepare working simulation examples.

The agent must not stop after implementing the physical calculations or command-line simulations. The final deliverable must be a functioning Streamlit web application.

If development time becomes limited, prioritize a complete and reliable Forward Lensing application over advanced or incomplete inverse reconstruction features.

---

## 14. Required Features and Scope

The following features define the project scope.

### 14.1 Physical Models and Calculations

1. Point Mass model.
2. Multiple Point Masses using the same point-mass calculation framework.
3. SIS model.
4. Gravitational potential calculation.
5. Deflection angle calculation.
6. Gravitational lens equation.
7. Einstein radius calculation.
8. Consistent coordinate transformations and unit conversions.

### 14.2 Simulations

9. Forward gravitational lensing.
10. Source image upload, built-in source selection, and dynamically configurable multiple background point sources with independent positions, distances, and relative brightness values.
11. Backward ray mapping, including source-specific mapping for different source distances and combination of their brightness contributions.
12. Configurable output image resolution and field of view.
13. Inverse source reconstruction using known lens parameters.
14. Reconstruction coverage map.

### 14.3 Visualizations

15. Two-dimensional gravitational potential contours.
16. Three-dimensional gravitational potential surfaces.
17. Three-dimensional spatial configuration.
18. Observer, lens, source, and light-path visualization.
19. Conceptual spatial-grid deformation.
20. Source, lensed-image, and reconstructed-image displays.

### 14.4 User Interface and Validation

21. Streamlit web application.
22. Separate Forward Lensing and Inverse Reconstruction sections.
23. Interactive parameter controls.
24. Automated tests using pytest.
25. README documentation.

Forward simulation must support all three mass models.

The inverse reconstruction should target support for all three mass models, but remains secondary to the primary Forward Lensing function.

---

## 15. Limitations and Assumptions

The initial implementation should document the following limitations:

- Weak-field approximation.
- Thin-lens approximation.
- Small-deflection approximation.
- Single foreground lens plane shared by all foreground mass components.
- Multiple background point sources may occupy different source distances; each source is evaluated using its own lens-to-source distance and distance ratio. This does not constitute a multiple-lens-plane model.
- Euclidean physical-distance approximation.
- No cosmological distance-redshift model.
- Geometric optics.
- Conservation of surface brightness.
- Known lens parameters for inverse reconstruction.
- Finite image resolution.
- Interpolation and numerical errors.
- Incomplete source-plane coverage.

The inverse reconstruction is not a blind solution to the full inverse lensing problem.

The three-dimensional potential surface is a visualization of gravitational potential, not a literal representation of curved spacetime.

The three-dimensional spatial configuration and grid deformation are conceptual visualizations of the lensing geometry and gravitational field. They are not a full numerical solution of photon trajectories in curved spacetime.

---

## 16. Expected Final Deliverables

The completed project should provide:

1. A working Python gravitational lensing simulator.
2. A Point-Mass Model supporting both single and multiple point masses.
3. An SIS mass model.
4. Forward-generated lensed images using all three configurations.
5. Inverse-reconstructed source images using known lens parameters.
6. Reconstruction coverage maps.
7. Two-dimensional and three-dimensional gravitational potential visualizations.
8. Interactive three-dimensional spatial configuration.
9. A functioning Streamlit web application.
10. Automated validation tests.
11. README documentation describing installation, execution, features, and limitations.

The primary deliverable is a functioning Forward Gravitational Lensing application that allows users to upload or select a background source, configure the foreground lens and distances, generate a lensed image, and examine the corresponding physical visualizations through the web interface.

Inverse Source Reconstruction is a secondary deliverable and should be implemented after the primary Forward Lensing functionality is complete.