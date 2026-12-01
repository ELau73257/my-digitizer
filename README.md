# Plot Digitizer (NE111)

A single-page Streamlit app for extracting x-y data from an image of a graph.

**Live app:** https://my-digitizer-xa7wasrh3ynctyvfxcfs45.streamlit.app/

## Features
- Upload PNG, JPG, GIF, TIFF (incl. 16-bit greyscale), BMP, WEBP – colour or greyscale
- 3-point calibration (origin, X-axis point, Y-axis point) using an affine transform, so rotated/skewed scans work
- Linear, logarithmic and semi-log axes
- Multiple named datasets, each with its own colour; undo, delete-nearest-point, clear, rename, delete dataset
- Smooth zoom (1x-20x) with the mouse wheel, the +/- buttons, a fine zoom slider or the Zoom tool (click to zoom in, Shift/right-click to zoom out)
- Live panning: drag the image or move the pan sliders and the picture slides as you go
- Re-order points: select a point by number or by clicking it, move it up/down/first/last/to any position, or sort by x / y / reverse
- Live editable table: editing x/y values moves the markers on the image
- CSV export: row 1 = dataset names, row 2 = axis names, then x,y values (datasets side by side)
- Built-in sample plot for trying the app

## Run locally
    pip install -r requirements.txt
    streamlit run streamlit_app.py
