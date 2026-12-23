"""Streamlit front end for the Gravitational Lensing Simulator."""
from __future__ import annotations

import io
from typing import Any

import numpy as np
import streamlit as st

from physics.mass_models import PointMassModel, SISModel
from physics.units import arcsec_to_rad
from simulation.forward import simulate_forward
from simulation.sources import (
    ImageSource,
    PointSource,
    PointSourceCollection,
    SyntheticSourceType,
    generate_synthetic_source_array,
    load_uploaded_source_image,
)
from visualization.image_plot import (
    plot_brightness_image,
    plot_point_sources,
)
from visualization.potential_plot import (
    plot_potential_contour,
    recommended_potential_half_width_ly,
)
from visualization.scene_3d import create_spatial_scene


st.set_page_config(
    page_title="Gravitational Lensing Simulator",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)


st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
    }

    .stApp {
        background: #0b0e14;
        color: #f1f5fb;
    }

    .block-container {
        padding-top: 1.3rem;
        padding-bottom: 3rem;
        max-width: 1800px;
    }

    section[data-testid="stSidebar"] {
        background: #111722;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #596579;
    }

    h1, h2, h3, h4, h5, h6 {
        color: #ffffff !important;
        letter-spacing: .01em;
    }

    .stApp,
    .stApp p,
    .stApp label,
    .stApp [data-testid="stWidgetLabel"],
    .stApp [data-testid="stMarkdownContainer"],
    .stApp [data-testid="stMarkdownContainer"] p,
    .stApp [data-testid="stMarkdownContainer"] li {
        color: #f1f5fb !important;
    }

    .stApp [data-testid="stCaptionContainer"],
    .stApp small {
        color: #cbd5e1 !important;
    }

    .stApp [data-testid="stExpander"] summary,
    .stApp [data-testid="stExpander"] summary p,
    .stApp [data-testid="stExpander"] summary span {
        color: #ffffff !important;
        font-weight: 600 !important;
    }

    .stApp [data-testid="stWidgetLabel"] p,
    .stApp [data-testid="stWidgetLabel"] label,
    .stApp .stSelectbox label,
    .stApp .stNumberInput label,
    .stApp .stSlider label {
        color: #ffffff !important;
    }

    /* Keep widget labels white, but use dark text inside the light input
       surfaces and dropdown options so the entered values remain readable. */
    .stApp input,
    .stApp textarea,
    .stApp [data-baseweb="select"] [role="combobox"],
    .stApp [data-baseweb="select"] [role="option"],
    .stApp [data-baseweb="input"] input {
        color: #111827 !important;
        -webkit-text-fill-color: #111827 !important;
        background-color: #ffffff !important;
    }

    .stApp [data-baseweb="select"] > div,
    .stApp [data-baseweb="input"] > div {
        background: #ffffff !important;
    }

    .stApp [data-baseweb="popover"] [role="listbox"],
    .stApp [data-baseweb="popover"] [role="option"] {
        color: #111827 !important;
        background-color: #ffffff !important;
    }

    .stApp input::placeholder,
    .stApp textarea::placeholder {
        color: #6b7280 !important;
        -webkit-text-fill-color: #6b7280 !important;
    }

    .stApp [data-testid="stExpander"] {
        border-color: #596579 !important;
    }

    .small-note {
        color: #d4deeb;
        font-size: .9rem;
    }

    div.stButton > button[kind="primary"] {
        background: #d7a84b;
        color: #10141d;
        border: 0;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


st.title("✦ Gravitational Lensing Simulator")

st.caption(
    "Forward gravitational lensing · weak-field · thin-lens "
    "· single foreground lens plane"
)


# ---------------------------------------------------------
# Session state
# ---------------------------------------------------------

if "lens_components" not in st.session_state:
    st.session_state.lens_components = [
        {
            "_id": 0,
            "mass": 1.0e11,
            "x": 0.0,
            "y": 0.0,
        }
    ]

# Give every lens component a persistent, UNIQUE identity. Duplicate IDs are
# especially dangerous in Streamlit: two different masses then share widget
# keys, so editing one can overwrite the other's displayed/input state and
# make both masses appear at the same coordinates in the plots.
_raw_ids = [
    int(component["_id"])
    for component in st.session_state.lens_components
    if "_id" in component
]
_next_id = max(_raw_ids, default=-1) + 1
_used_ids = set()
for _index, _component in enumerate(st.session_state.lens_components):
    _component_id = int(_component.get("_id", _index))
    if _component_id in _used_ids:
        _component_id = _next_id
        _next_id += 1
    _component["_id"] = _component_id
    _used_ids.add(_component_id)

if "next_lens_component_id" not in st.session_state:
    st.session_state.next_lens_component_id = _next_id
else:
    st.session_state.next_lens_component_id = max(
        int(st.session_state.next_lens_component_id), _next_id,
    )

if "point_sources" not in st.session_state:
    st.session_state.point_sources = [
        {
            "x": 2500.0,
            "y": 0.0,
            "distance": 2.0e9,
            "brightness": 1.0,
        }
    ]

if "last_result" not in st.session_state:
    st.session_state.last_result = None


left, right = st.columns(
    [1.28, 0.92],
    gap="large",
)


# =========================================================
# RIGHT: INPUT CONTROLS
# =========================================================

with right:

    # -----------------------------------------------------
    # Foreground lens
    # -----------------------------------------------------

    st.subheader("Foreground lens configuration")

    lens_kind = st.selectbox(
        "Foreground mass model",
        [
            "Point Mass",
            "Multiple Point Masses",
	    "SIS",
        ],
        key="lens_kind",
    )

    dl_ly = st.number_input(
        "Lens distance Dₗ (ly; observer → lens plane)",
        min_value=1.0,
        value=1.0e9,
        step=1.0e7,
        format="%.4e",
        key="dl_ly",
    )

    if lens_kind in (
        "Point Mass",
        "Multiple Point Masses",
    ):

        if lens_kind == "Point Mass":
            st.caption("A single point mass (N = 1).")
            active_lens_components = (
                st.session_state.lens_components[:1]
            )
        else:
            st.caption(
                "All foreground point masses share the same lens plane Dₗ. "
                f"Configured components: {len(st.session_state.lens_components)}."
            )
            active_lens_components = st.session_state.lens_components

        for i, component in enumerate(active_lens_components):
            component_id = int(component["_id"])

            with st.expander(
                f"Point mass {i + 1}",
                expanded=True,
            ):

                component["mass"] = st.number_input(
                    "Mass (M☉)",
                    min_value=0.0,
                    value=float(component["mass"]),
                    step=1.0e9,
                    format="%.4e",
                    key=f"lens_mass_{component_id}",
                )

                c1, c2 = st.columns(2)

                component["x"] = c1.number_input(
                    "xᵢ (ly)",
                    value=float(component["x"]),
                    step=100.0,
                    key=f"lens_x_{component_id}",
                )

                component["y"] = c2.number_input(
                    "yᵢ (ly)",
                    value=float(component["y"]),
                    step=100.0,
                    key=f"lens_y_{component_id}",
                )

                if (
                    lens_kind == "Multiple Point Masses"
                    and len(st.session_state.lens_components) > 1
                ):

                    if st.button(
                        f"Remove mass {i + 1}",
                        key=f"remove_mass_{component_id}",
                    ):
                        st.session_state.lens_components.pop(i)
                        st.rerun()

        if lens_kind == "Multiple Point Masses":
            st.caption(
                "Lens coordinates currently loaded: "
                + "; ".join(
                    f"M{i + 1}=({component['x']:g}, {component['y']:g}) ly"
                    for i, component in enumerate(active_lens_components)
                )
            )

            if st.button(
                "＋ Add point mass",
                key="add_mass",
            ):

                new_component_id = int(
                    st.session_state.next_lens_component_id
                )
                st.session_state.next_lens_component_id = (
                    new_component_id + 1
                )
                st.session_state.lens_components.append(
                    {
                        "_id": new_component_id,
                        "mass": 1.0e10,
                        "x": 5000.0,
                        "y": 0.0,
                    }
                )

                st.rerun()

    else:

        sigma = st.number_input(
            "Velocity dispersion σᵥ (km/s)",
            min_value=0.0,
            value=220.0,
            step=5.0,
            key="sis_sigma",
        )

        c1, c2 = st.columns(2)

        sis_x = c1.number_input(
            "Lens center xₗ (ly)",
            value=0.0,
            step=100.0,
            key="sis_x",
        )

        sis_y = c2.number_input(
            "Lens center yₗ (ly)",
            value=0.0,
            step=100.0,
            key="sis_y",
        )


    st.divider()


    # -----------------------------------------------------
    # Background sources
    # -----------------------------------------------------

    st.subheader("Background source configuration")

    source_mode = st.selectbox(
        "Source input",
        [
            "Built-in point source",
            "Multiple point sources",
            "Synthetic source image",
            "Upload source image",
        ],
        key="source_mode",
    )

    source_object: Any = None
    source_for_preview: Any = None
    source_distance_preview: float | None = None


    if source_mode in (
        "Built-in point source",
        "Multiple point sources",
    ):

        if source_mode == "Built-in point source":

            source_specs = [
                {
                    "x": 2500.0,
                    "y": 0.0,
                    "distance": 2.0e9,
                    "brightness": 1.0,
                }
            ]

        else:

            for i, spec in enumerate(
                st.session_state.point_sources
            ):

                with st.expander(
                    f"Background point source {i + 1}",
                    expanded=True,
                ):

                    c1, c2 = st.columns(2)

                    spec["x"] = c1.number_input(
                        "xₛ (ly)",
                        value=float(spec["x"]),
                        step=100.0,
                        key=f"src_x_{i}",
                    )

                    spec["y"] = c2.number_input(
                        "yₛ (ly)",
                        value=float(spec["y"]),
                        step=100.0,
                        key=f"src_y_{i}",
                    )

                    spec["distance"] = st.number_input(
                        "Dₛ (ly; observer → source)",
                        min_value=1.0,
                        value=float(spec["distance"]),
                        step=1.0e7,
                        format="%.4e",
                        key=f"src_d_{i}",
                    )

                    spec["brightness"] = st.slider(
                        "Relative brightness b (0–1)",
                        0.0,
                        1.0,
                        float(spec["brightness"]),
                        0.01,
                        key=f"src_b_{i}",
                    )

                    if (
                        len(st.session_state.point_sources) > 1
                        and st.button(
                            f"Remove source {i + 1}",
                            key=f"remove_src_{i}",
                        )
                    ):

                        st.session_state.point_sources.pop(i)
                        st.rerun()

            if st.button(
                "＋ Add background point source",
                key="add_source",
            ):

                st.session_state.point_sources.append(
                    {
                        "x": -2500.0,
                        "y": 1800.0,
                        "distance": 2.5e9,
                        "brightness": 0.7,
                    }
                )

                st.rerun()

            source_specs = st.session_state.point_sources


        if source_mode == "Built-in point source":

            x = st.number_input(
                "Source xₛ (ly)",
                value=2500.0,
                step=100.0,
                key="single_src_x",
            )

            y = st.number_input(
                "Source yₛ (ly)",
                value=0.0,
                step=100.0,
                key="single_src_y",
            )

            ds = st.number_input(
                "Source distance Dₛ (ly)",
                min_value=1.0,
                value=2.0e9,
                step=1.0e7,
                format="%.4e",
                key="single_src_d",
            )

            brightness = st.slider(
                "Relative brightness b",
                0.0,
                1.0,
                1.0,
                0.01,
                key="single_src_b",
            )

            source_specs = [
                {
                    "x": x,
                    "y": y,
                    "distance": ds,
                    "brightness": brightness,
                }
            ]


        point_objects = [
            PointSource.from_user_units(
                x_ly=s["x"],
                y_ly=s["y"],
                distance_ly=s["distance"],
                relative_brightness=s["brightness"],
                label=f"Source {i + 1}",
            )
            for i, s in enumerate(source_specs)
        ]

        source_object = PointSourceCollection(
            point_objects
        )

        source_for_preview = source_object

        st.caption(
            "b = 1 is the normalized reference maximum input brightness; "
            "b = 0 means no emission. It is not physical luminosity."
        )


    else:

        if source_mode == "Synthetic source image":

            synthetic_kind = st.selectbox(
                "Synthetic template",
                [
                    "circular",
                    "elliptical",
                    "multiple_spots",
                    "galaxy",
                ],
            )

            image_array = generate_synthetic_source_array(
                SyntheticSourceType(synthetic_kind),
                resolution=256,
            )

        else:

            uploaded = st.file_uploader(
                "Upload source image (PNG / JPEG / TIFF)",
                type=[
                    "png",
                    "jpg",
                    "jpeg",
                    "tif",
                    "tiff",
                ],
            )

            image_array = None


        center_c1, center_c2 = st.columns(2)

        center_x = center_c1.number_input(
            "Image center xₛ (ly)",
            value=0.0,
            step=100.0,
            key="image_x",
        )

        center_y = center_c2.number_input(
            "Image center yₛ (ly)",
            value=0.0,
            step=100.0,
            key="image_y",
        )

        image_ds = st.number_input(
            "Image distance Dₛ (ly)",
            min_value=1.0,
            value=2.0e9,
            step=1.0e7,
            format="%.4e",
            key="image_ds",
        )

        angular_size = st.number_input(
            "Longer image dimension (arcsec)",
            min_value=0.01,
            value=4.0,
            step=0.25,
            key="image_angular_size",
        )


        if (
            source_mode == "Upload source image"
            and uploaded is not None
        ):

            try:
                source_object = load_uploaded_source_image(
                    io.BytesIO(uploaded.getvalue()),
                    center_x_ly=center_x,
                    center_y_ly=center_y,
                    distance_ly=image_ds,
                    angular_size_arcsec=angular_size,
                )

            except Exception as exc:
                st.error(
                    f"Could not read uploaded image: {exc}"
                )

        elif source_mode == "Synthetic source image":

            source_object = ImageSource.from_user_units(
                image_array,
                center_x,
                center_y,
                image_ds,
                angular_size_arcsec=angular_size,
                source_kind=f"synthetic:{synthetic_kind}",
            )


        if source_object is not None:
            source_for_preview = source_object
            source_distance_preview = image_ds


    st.divider()


    # -----------------------------------------------------
    # Image-plane settings
    # -----------------------------------------------------

    st.subheader("Image-plane settings")

    resolution = st.selectbox(
        "Output resolution",
        [512, 1024, 2048],
        index=1,
        key="resolution",
    )

    fov_arcsec = st.number_input(
        "Image-plane field of view (arcsec)",
        min_value=0.01,
        value=8.0,
        step=0.5,
        key="fov_arcsec",
    )

    st.caption(
        f"Angular pixel scale: "
        f"{fov_arcsec / resolution:.5g} arcsec/pixel"
    )

    st.caption(
        "The potential plot shows two-dimensional equipotential "
        "contour lines on the lens plane (z = Dₗ)."
    )

    run = st.button(
        "Run forward simulation",
        type="primary",
        use_container_width=True,
    )


# =========================================================
# BUILD MASS MODEL
# =========================================================

try:

    if lens_kind in (
        "Point Mass",
        "Multiple Point Masses",
    ):

        active_components = (
            st.session_state.lens_components[:1]
            if lens_kind == "Point Mass"
            else st.session_state.lens_components
        )
        if not active_components:
            raise ValueError("At least one foreground point mass is required.")

        masses = [
            component["mass"]
            for component in active_components
        ]

        positions = [
            (component["x"], component["y"])
            for component in active_components
        ]

        mass_model = PointMassModel.from_user_units(
            masses,
            positions,
            dl_ly,
        )

    else:

        mass_model = SISModel.from_user_units(
            sigma,
            (sis_x, sis_y),
            dl_ly,
        )

except Exception as exc:

    mass_model = None
    model_error = str(exc)

else:

    model_error = None


# =========================================================
# CURRENT INPUT SIGNATURE
# =========================================================

current_signature = None

if mass_model is not None and source_object is not None:

    try:

        source_object.validate(
            lens_distance_m=mass_model.lens_distance
        )

        current_signature = repr(
            (
                mass_model.get_parameters(),
                source_object.to_metadata(
                    lens_distance_m=mass_model.lens_distance
                ),
                int(resolution),
                float(fov_arcsec),
            )
        )

    except Exception:
        current_signature = None


# =========================================================
# LEFT: VISUALIZATION AND RESULTS
# =========================================================

with left:

    st.subheader("3D spatial configuration")

    if mass_model is not None:

        try:

            if source_for_preview is not None:

                source_for_preview.validate(
                    lens_distance_m=mass_model.lens_distance
                )

            scene = create_spatial_scene(
                mass_model,
                source_for_preview,
                source_distance_ly=source_distance_preview,
            )

            st.plotly_chart(
                scene,
                use_container_width=True,
                config={"displaylogo": False},
            )

            st.caption(
                "The line-of-sight z axis follows the observer → source "
                "direction. The grid deformation and light paths are "
                "schematic visualizations."
            )

        except Exception as exc:

            st.warning(
                f"3D preview unavailable: {exc}"
            )

    else:

        st.error(model_error)


    # -----------------------------------------------------
    # Run simulation
    # -----------------------------------------------------

    if run:

        try:

            if mass_model is None:
                raise ValueError(
                    model_error or "Invalid lens model."
                )

            if source_object is None:
                raise ValueError(
                    "Select or upload a valid background source before running."
                )

            fov_rad = float(
                arcsec_to_rad(fov_arcsec)
            )

            result = simulate_forward(
                source_object,
                mass_model,
                resolution=int(resolution),
                field_of_view_rad=fov_rad,
            )

            st.session_state.last_result = {
                "result": result,
                "source": source_object,
                "mass_model": mass_model,
                "signature": current_signature,
            }

            st.success(
                "Forward simulation completed."
            )

        except Exception as exc:

            st.error(
                f"Simulation failed: {exc}"
            )


    # -----------------------------------------------------
    # Display results
    # -----------------------------------------------------

    saved = st.session_state.last_result

    if (
        saved is not None
        and saved.get("signature") == current_signature
    ):

        st.divider()

        st.subheader("Simulation results")

        result = saved["result"]

        st.caption(
            f"Resolution: {result['resolution']} × "
            f"{result['resolution']} · "
            f"Field of view: {fov_arcsec:g} arcsec"
        )


        # Potential contour

        st.markdown(
            "**Gravitational potential on the lens plane — "
            "equipotential contours**"
        )

        half_width_ly = (
            float(dl_ly)
            * np.tan(
                float(arcsec_to_rad(fov_arcsec)) / 2.0
            )
            * 4.0
        )
        half_width_ly = recommended_potential_half_width_ly(
            mass_model, half_width_ly
        )

        st.pyplot(
            plot_potential_contour(
                mass_model,
                half_width_ly=half_width_ly,
                resolution=301,
                levels=10,
            ),
            use_container_width=True,
        )


        # Original source

        st.markdown(
            "**Original source / configured point sources**"
        )

        if isinstance(saved["source"], ImageSource):

            st.pyplot(
                plot_brightness_image(
                    saved["source"].image,
                    "Original Source Image",
                ),
                use_container_width=True,
            )

        else:

            st.pyplot(
                plot_point_sources(saved["source"]),
                use_container_width=True,
            )


        # Lensed image

        st.markdown(
            "**Simulated lensed image**"
        )

        st.pyplot(
            plot_brightness_image(
                result["lensed_image"],
                "Simulated Lensed Image",
            ),
            use_container_width=True,
        )


    elif saved is not None:

        st.info(
            "The input parameters have changed. "
            "Run the simulation again to update these results."
        )


# =========================================================
# INVERSE RECONSTRUCTION
# =========================================================

st.divider()

st.subheader("Inverse Source Reconstruction")

st.info(
    "The inverse reconstruction interface will be added after "
    "the forward application is integrated and validated, "
    "as specified in the project development priorities."
)
