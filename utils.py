import zwoasi as asi
import numpy as np
from astropy.io import fits
import os
import time

import zwoasi as asi


# Initialize ASI from dll
asi.init("C:\\Users\\astrotech\\Documents\\astrotech_2026\\ASICamera2.dll") 

num_cameras = asi.get_num_cameras() 
print(f"Number of cameras found: {num_cameras} (Hopefully > 0)") 

for camera_id in range(num_cameras):
    #Test printing the camera temperature
    camera = asi.Camera(camera_id)

    # Turn on cooling and set target temperature to 20C
    camera.set_control_value(asi.ASI_TARGET_TEMP, 20)  # target temperature
    camera.set_control_value(asi.ASI_COOLER_ON, 1)       # turn cooler on

def acquire_images(tint, Ncoadd, outdir=None, prefix="image", gain_dB=20, verbose=True,camera_id = 0):
    """
    Acquire a series of images from a ZWO ASI camera using zwoasi.

    Parameters
    ----------
    tint : float or int
        Exposure time in microseconds (us) to set for the camera.
    Ncoadd : int
        Number of images to acquire (coadds). Each image will be acquired 
        sequentially with the same exposure time.
    outdir : str or None
        Directory where to save the combined (mean) image as a FITS file. 
        If None, no file is saved.
    prefix : str
        Prefix for the output FITS file name. This will be used to create 
        the filename in the format `prefix_tint{tint}_N{Ncoadd}.fits`.
    gain_dB : int
        Camera gain in dB.
    verbose : Bool
        Print temperature, med value, etc.
    camera_id : int
        ID of the camera when more than one cameras are plugged in.

    Returns
    -------
    np.ndarray
        3D numpy array of shape (Ncoadd, height, width), where each slice 
        along the first axis is a single acquired image.

    Raises
    ------
    RuntimeError
        If no cameras are detected or if no complete images are acquired.

    Notes
    -----
    - This function connects to the first detected camera, sets the exposure 
      time, and acquires Ncoadd images.
    - The camera is initialized and deinitialized within the function.
    - All resources are released after acquisition.
    - If outdir is provided, the mean image is saved as a FITS file with 
      STACK and MEAN extensions.
    """

    # Check for cameras
    num_cameras = asi.get_num_cameras()
    if num_cameras == 0:
        raise RuntimeError("No cameras detected.")
    
    camera = asi.Camera(camera_id)
    if verbose:
        print(f"Camera id {camera_id} selected.")

    # Connect to first camera
    camera_info = camera.get_camera_property()

    # Configure camera controls
    camera.set_control_value(asi.ASI_GAIN, 10*gain_dB)               # Gain = 0
    camera.set_control_value(asi.ASI_EXPOSURE, int(tint))   # Exposure in us
    camera.set_control_value(asi.ASI_BANDWIDTHOVERLOAD, 80) # USB bandwidth
    camera.disable_dark_subtract()

    # Set image format to RAW16 (monochrome, 16-bit)
    camera.set_image_type(asi.ASI_IMG_RAW16)

    # Read detector temperature
    temperature, _ = camera.get_control_value(asi.ASI_TEMPERATURE)
    temperature = temperature / 10.0  # ZWO returns temp * 10
    if verbose:
        print(f"Camera temperature: {temperature}C")

    # Acquire images
    images = []

    # camera.start_video_capture()

    for i in range(Ncoadd):
        # data = camera.capture_video_frame()/16
        data = camera.capture()/16

        if verbose:
            print(f"Median of the image: {np.nanmedian(data)} ADU")

        images.append(data)

        # Save individual FITS if requested
        if outdir is not None:
            os.makedirs(outdir, exist_ok=True)
            fits_path = os.path.join(outdir, prefix + f"_tint{int(tint)}_image_{i}.fits")

            hdu_stack = fits.PrimaryHDU()
            hdu1 = fits.ImageHDU(data, name='DATA')
            hdul = fits.HDUList([hdu_stack, hdu1])

            # Add metadata to headers
            for hdu in hdul:
                hdu.header['DETTEMP'] = (float(temperature), 'Detector temperature in deg C')
                hdu.header['EXPTIME'] = (float(tint), 'Exposure time in microseconds')
                hdu.header['GAIN'] = (gain_dB, 'Gain in dB')
                hdu.header['CAMERA'] = (camera_info['Name'], 'Camera model')

            hdul.writeto(fits_path, overwrite=True)
            if verbose:
                print(f"Saved image to {fits_path}")
    
    # camera.stop_video_capture()

    # # Clean up
    # camera.close()

    if not images:
        raise RuntimeError("No complete images acquired.")

    stack = np.stack(images, axis=0)

    # Save as FITS if requested
    if outdir is not None:
        os.makedirs(outdir, exist_ok=True)
        mean_image = np.nanmedian(stack, axis=0)
        fits_path = os.path.join(outdir, prefix + f"_tint{int(tint)}_coadd{Ncoadd}.fits")

        hdu_stack = fits.PrimaryHDU()
        hdu1 = fits.ImageHDU(mean_image, name='MED')
        hdul = fits.HDUList([hdu_stack, hdu1])

        # Add metadata to headers
        for hdu in hdul:
            hdu.header['DETTEMP'] = (float(temperature), 'Detector temperature in deg C')
            hdu.header['EXPTIME'] = (float(tint), 'Exposure time in microseconds')
            hdu.header['GAIN'] = (gain_dB, 'Gain in dB')
            hdu.header['CAMERA'] = (camera_info['Name'], 'Camera model')

        hdul.writeto(fits_path, overwrite=True)
        
        if verbose:
            print(f"Saved stack and mean image to {fits_path}")

    return stack
