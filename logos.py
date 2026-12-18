"""The app's logo, and one logo per action (action logos use only the viewer's palette)."""

from arkitekt import App

APP = "dicom_converter"

APP_LOGO = f"{APP}_logo"

# A head in axial section, its slices lifting into a placed stack.
APP_LOGO_SOURCE = """
<Blok kind="agent" context="logo">
<Logo viewBox="0 0 64 64" title="dicom-converter">
  <Rect x="0" y="0" width="64" height="64" rx="14" fill="ink" />
  <Ellipse cx="22" cy="24" rx="12" ry="14" fill="surface" />
  <Ellipse cx="22" cy="24" rx="9" ry="11" fill="muted" />
  <Path d="M22 14v20" stroke="ink" strokeWidth="1.4" strokeLinecap="round" />
  <Ellipse cx="17.5" cy="21" rx="2.5" ry="4" fill="spectrum-blue" fillOpacity="0.8" />
  <Ellipse cx="26.5" cy="21" rx="2.5" ry="4" fill="spectrum-blue" fillOpacity="0.8" />
  <Path d="M38 22h4a4 4 0 0 1 4 4v5" fill="none" stroke="muted" strokeWidth="2.4" strokeLinecap="round" />
  <Path d="M42.5 28 46 31.5 49.5 28" fill="none" stroke="muted" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
  <G stroke="ink" strokeWidth="1.6" strokeLinejoin="round">
    <Polygon points="40,44 56,50 40,56 24,50" fill="surface" />
    <Polygon points="40,39 54,44.5 40,50 26,44.5" fill="spectrum-blue" fillOpacity="0.7" />
    <Polygon points="40,34 52,38.5 40,43 28,38.5" fill="spectrum-blue" />
  </G>
  <Rect x="0.5" y="0.5" width="63" height="63" rx="13.5" fill="none" stroke="muted" strokeOpacity="0.3" strokeWidth="1" />
</Logo>
</Blok>
"""

ACTION_LOGOS: dict[str, str] = {
    # An axial head section, and the volume's slices lifting out of it.
    "convert_dicom_to_datasets": """
<Blok kind="action" context="logo">
<Logo viewBox="0 0 24 24" title="Convert DICOM to Datasets">
  <Ellipse cx="7" cy="7" rx="4.5" ry="5" fill="surface" stroke="ink" strokeWidth="1.5" />
  <Path d="M7 3.5v7" stroke="ink" strokeWidth="1.1" strokeLinecap="round" />
  <Circle cx="5.5" cy="6.5" r="1.2" fill="brand" />
  <Circle cx="8.5" cy="6.5" r="1.2" fill="brand" />
  <Path d="M13 6h2a2 2 0 0 1 2 2v1.5" fill="none" stroke="brand-strong" strokeWidth="1.6" strokeLinecap="round" animate="draw" />
  <Path d="M15.25 8 17 9.75 18.75 8" fill="none" stroke="brand-strong" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
  <G stroke="ink" strokeWidth="1.4" strokeLinejoin="round">
    <Polygon points="13,15.5 21.5,18.75 13,22 4.5,18.75" fill="brand-soft" animate="float" animateDelay="0.3" />
    <Polygon points="13,13 19,15.5 13,18 7,15.5" fill="brand" animate="float" animateDelay="0.15" />
    <Polygon points="13,10.75 16.5,12.25 13,13.75 9.5,12.25" fill="brand-strong" animate="float" />
  </G>
</Logo>
</Blok>
""",
}


def logo_of(action: str) -> str:
    """The name of the action logo blok that draws ``action``."""
    if action not in ACTION_LOGOS:
        raise KeyError(f"No logo is drawn for the action {action!r}")
    return f"{APP}_{action}"


def declare_logos(app: App) -> None:
    app.blok(
        APP_LOGO,
        APP_LOGO_SOURCE,
        description="A stack of scanner slices lifting into a placed volume.",
        default=True,
    )
    for action, source in ACTION_LOGOS.items():
        app.blok(logo_of(action), source)
