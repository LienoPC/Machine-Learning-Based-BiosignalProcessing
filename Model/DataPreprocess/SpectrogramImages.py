import os
import numpy as np
import scipy.signal as signal
import cv2
import pywt
from pandas.core.dtypes.inference import is_integer
from scipy.signal import butter, filtfilt, decimate, resample_poly
from scipy.signal import lfilter_zi
from scipy.signal import lfilter
import matplotlib.pyplot as plt
import neurokit2 as nk

def augment_signal(epoch, amp_low=0.7, amp_high=1.4, noise_std=1e-3):
    f = np.random.uniform(amp_low, amp_high)
    epoch2 = epoch * f
    epoch2 = epoch2 + np.random.normal(0, noise_std, size=epoch2.shape)
    return epoch2

class SignalPreprocess():

    def __init__(self, fs, lowcut = 0.5, highcut=6, order=6):
        self.lowcut = lowcut
        self.highcut = highcut
        self.fs = fs


    def epoch_to_spectrogram_image(self, epoch_data, lowfreq=None, highfreq=None, freqbin=1, output_size=(224, 224)):
        """
        Turn one window of raw signal (epoch_data) into a 3-channel image spectrogram
        :param epoch_data: 1D array of raw signal data
        :param fs: Sampling frequency (Hz)
        :param lowfreq: Lower frequency for spectrogram
        :param highfreq: Higher frequency for spectrogram
        :param freqbin: Frequency resolution (Hz)
        :param output_size: Desired output image dimensions (width, height)
        :return: Spectrogram image computed
        """

        lowfreq = lowfreq or self.lowcut
        highfreq = highfreq or self.highcut
        # Filter the 1D time signal
        #epoch_data = self.apply_bandpass_filter(epoch_data)

        # STFT-based spectrogram
        f, t, ps = signal.spectrogram(epoch_data, self.fs, window='hann', nperseg=self.fs, noverlap=None)

        # Mantain only interesting frequencies
        mask = (f >= lowfreq) & (f <= highfreq)
        ps = ps[mask, :]

        # db-scale
        logp = 10 * np.log10(ps + 1e-10)

        # Flip low frequencies at the bottom
        logp = np.flip(logp)

        # Normalize to [0,1]
        logp = (logp - logp.min()) / (logp.max() - logp.min())

        # Create the image
        img = np.stack([logp] * 3, axis=-1)
        img = cv2.resize(img, output_size, interpolation=cv2.INTER_LINEAR)
        img = (img * 255).astype(np.uint8)

        return img

    def entire_signal_to_spectrogram_images(self, raw_signal, epoch_length_sec=15, overlap=0.5,
                                             lowfreq=0.5, highfreq=12, freqbin=1,
                                             output_size=(224, 224), output_folder='Log/output_spectrograms', additional_path='Dataset'):
        """
        Process an entire vector of raw biosignal into a grayscale spectrogram images. Saves results in a folder to be used later

        Parameters:
          raw_signal: 1D array of signal data
          fs: Sampling frequency (Hz)
          epoch_length_sec: Duration of each epoch in seconds
          overlap: Percentage overlap between epochs (0 to 1)
          lowfreq: Lower frequency for spectrogram
          highfreq: Upper frequency for spectrogram
          freqbin: Frequency resolution (Hz)
          output_size: Desired output image dimensions (width, height)
          output_folder: Folder to save the output images

        Returns:
          List of normalized spectrogram arrays for each window (called epoch).
        """
        # Calculate epoch parameters
        epoch_samples = int(epoch_length_sec * self.fs)
        hop = int(epoch_samples * (1 - overlap))
        total_samples = len(raw_signal)
        num_epochs = int(np.floor((total_samples - epoch_samples) / hop) + 1)
        os.makedirs(output_folder, exist_ok=True)

        spectrograms = []

        # Process each window
        for epoch_idx in range(num_epochs):
            start = epoch_idx * hop
            end = start + epoch_samples
            epoch_data = raw_signal[start:end]

            # Compute spectrogram:
            # Use a window length equal to fs
            nperseg = self.fs
            # Let the function use a default 50% overlap for the STFT
            f, t, ps = signal.spectrogram(epoch_data, fs=self.fs, window='hann', nperseg=nperseg, noverlap=None)

            # Select only the frequency bins of interest
            freq_indices = np.where((f >= lowfreq) & (f <= highfreq))[0]
            ps_selected = ps[freq_indices, :]

            # Convert power spectral density to dB scale
            logpower = 10 * np.log10(ps_selected + 1e-10)

            # Flip vertically so that low frequencies appear at the bottom
            logpower_flipped = np.flipud(logpower)
            spectrograms.append(logpower_flipped)

        # Stack all spectrograms along a new third axis:
        # shape = (n_freq_bins, n_time_bins, n_epochs)
        all_specs = np.stack(spectrograms, axis=2)

        # Compute the grand mean over all epochs
        grand_mean = np.mean(all_specs, axis=2)

        # Subtract the grand mean from each epoch
        specs_mean_sub = all_specs - grand_mean[:, :, np.newaxis]

        global_min = np.min(specs_mean_sub)
        global_max = np.max(specs_mean_sub)

        # Normalize each spectrogram to the [0, 1] range
        norm_specs = []
        for i in range(specs_mean_sub.shape[2]):
            spec = specs_mean_sub[:, :, i]
            norm_spec = (spec - global_min) / (global_max - global_min)
            norm_specs.append(norm_spec)

        os.makedirs(output_folder, exist_ok=True)
        epoch_base = len(os.listdir(output_folder))
        img_list_path = []
        # Process each normalized spectrogram:
        # replicate to 3 channels, resize, and save as an image
        for i, norm_spec in enumerate(norm_specs):
            img = np.stack([norm_spec] * 3, axis=-1)
            # Resize to output_size using nearest neighbor interpolation
            img_resized = cv2.resize(img, output_size, interpolation=cv2.INTER_LINEAR)
            img_uint8 = (img_resized * 255).astype(np.uint8)

            filename = os.path.join(output_folder, f"epoch_{i + epoch_base}.jpg")
            cv2.imwrite(filename, img_uint8)
            filename = additional_path + filename
            img_list_path.append(filename)

        print(f"Saved {len(norm_specs)} spectrogram images to '{output_folder}'")

        return img_list_path


    def cwt_to_scalogram_image(self, coefficients, times=None, vmin=None, vmax=None, cmap_name='jet', n_colors=128, output_size=(224,224), interpolation=cv2.INTER_LINEAR, pmin=1.0, pmax=99.0):
        """
        Convert CWT coefficients into an RGB scalogram image using discrete jet color map (128 colors)

        :param coefficients: Complex CWT coefficients, output of signal.cwt; Shape: (n_scales, len(raw_signal))
        :param freqs: Center frequencies corresponding to each scale
        :param times: 1D array of time. If none, columns are considered in order
        :param vmin: Min magnitude value to normalize colormap
        :param vmax: Max magnitude value to normalize colormap
        :param cmap_name: Name of the Matplotlib colormap to use ('jet' default)
        :param n_colors: Number of discrete colors in the map (128 default)
        :param output_size: Size of the created image
        :param interpolation: Type of interpolation used for resize
        :return: The scalogram as an RGB uint8 image
        """
        # Image is created on magnitude
        magnitude = np.abs(coefficients)
        x = np.log1p(magnitude)
        # Normalize to [0,1] value
        if vmin is None:
            vmin = x.min()
        if vmax is None:
            vmax = x.max()

        den = (vmax - vmin)
        if den <= 1e-9:
            den = 1e-9

        normalized = np.clip((x - vmin) / den, 0, 1)

        # Compute colormap
        cmap = plt.get_cmap(cmap_name, n_colors)
        rgba_img = cmap(normalized)
        rgb_img = (rgba_img[..., :3] * 255).astype(np.uint8)
        rgb_img = np.flipud(rgb_img)

        # Resize
        if output_size is not None:
            rgb_img = cv2.resize(rgb_img, output_size, interpolation=interpolation)

        return rgb_img

    def cwt_to_scalogram_log_image(self, coefficients, mu=None, sigma=None, cmap_name='jet', n_colors=128, output_size=(224,224), interpolation=cv2.INTER_LINEAR, k=4.0):
        """
        Convert CWT coefficients into an RGB scalogram image using discrete jet color map (128 colors)

        :param coefficients: Complex CWT coefficients, output of signal.cwt; Shape: (n_scales, len(raw_signal))
        :param times: 1D array of time. If none, columns are considered in order
        :param mu: mu value to normalize colormap
        :param sigma: sigma value to normalize colormap
        :param cmap_name: Name of the Matplotlib colormap to use ('jet' default)
        :param n_colors: Number of discrete colors in the map (128 default)
        :param output_size: Size of the created image
        :param interpolation: Type of interpolation used for resize
        :return: The scalogram as an RGB uint8 image
        """
        # Image is created on magnitude
        magnitude = np.abs(coefficients)

        x = np.log1p(magnitude)
        z = (x - mu) / sigma
        zc = np.clip(z, -k, k)
        I = (zc + k) / (2.0 * k)
        # Compute colormap
        cmap = plt.get_cmap(cmap_name, n_colors)
        rgba_img = cmap(I)
        rgb_img = (rgba_img[..., :3] * 255).astype(np.uint8)
        rgb_img = np.flipud(rgb_img)

        # Resize
        if output_size is not None:
            rgb_img = cv2.resize(rgb_img, output_size, interpolation=interpolation)

        return rgb_img

    def epoch_to_scalogram_coef_pywt(self, epoch_data, num_scales=32, freq_min=0.08, freq_max=2):
        """
        Compute the continuous wavelet transform using PyWavelets methods and creates a scalogram RGB image
        :param epoch_data: 1D Array of input signal
        :param num_scales: Number of wavelet scales
        :param freq_min: Minimum center frequency for the lowest scale in Hz
        :param freq_max: Maximum center frequency for the highest scale in Hz
        :return: (DIM, DIM, DIM, 3) array image
        """
        wavelet = pywt.ContinuousWavelet('cmor2.0-1.0')
        #freqs = np.linspace(freq_min, freq_max, num_scales)
        freqs = np.logspace(np.log10(freq_min), np.log10(freq_max), num_scales)

        fc = pywt.central_frequency(wavelet)
        scales = fc * self.fs / freqs

        max_scale = fc * self.fs / freq_min
        pad_len = int(np.ceil(4 * max_scale))
        #pad_len = len(epoch_data)

        # Padding data to avoid edge effects when applying CWT
        data_p = np.pad(epoch_data, pad_width=pad_len, mode='symmetric')
        coef_p, freq = pywt.cwt(data_p, scales, sampling_period=1/self.fs, wavelet=wavelet, method='fft')

        coef_p /= np.sqrt(scales)[:, None]

        # Scale CWT coefficients
        coef = coef_p[:, pad_len: pad_len + len(epoch_data)]

        return coef


    def epoch_to_scalogram_image_pywt(self, epoch_data, num_scales=32, freq_min=0.08, freq_max=2):
        """
        Compute the continuous wavelet transform using PyWavelets methods and creates a scalogram RGB image
        :param epoch_data: 1D Array of input signal
        :param num_scales: Number of wavelet scales
        :param freq_min: Minimum center frequency for the lowest scale in Hz
        :param freq_max: Maximum center frequency for the highest scale in Hz
        :return: (DIM, DIM, DIM, 3) array image
        """
        wavelet = pywt.ContinuousWavelet('cmor2.0-1.0')
        #freqs = np.linspace(freq_min, freq_max, num_scales)
        freqs = np.logspace(np.log10(freq_min), np.log10(freq_max), num_scales)

        fc = pywt.central_frequency(wavelet)
        scales = fc * self.fs / freqs

        max_scale = fc * self.fs / freq_min
        pad_len = int(np.ceil(4 * max_scale))
        #pad_len = len(epoch_data)

        # Padding data to avoid edge effects when applying CWT
        data_p = np.pad(epoch_data, pad_width=pad_len, mode='symmetric')
        coef_p, freq = pywt.cwt(data_p, scales, sampling_period=1/self.fs, wavelet=wavelet, method='fft')

        coef_p /= np.sqrt(scales)[:, None]

        # Scale CWT coefficients
        coef = coef_p[:, pad_len: pad_len + len(epoch_data)]

        scalogram_image = self.cwt_to_scalogram_image(coef, freq, vmin=6.2145067719799685e-12, vmax=0.014754375303834449, interpolation=cv2.INTER_LINEAR)
        return scalogram_image

    def resample_epoch(self, epoch_data, fs_data):
        """
        Resamples an input signal to the target scalogram image sampling frequency
        :param epoch_data: 1D Array of input signal
        :param fs_data: Sampling rate of the input signal
        :return: 1D Array of the resampled signal
        """
        if fs_data == self.fs:
            return epoch_data

        #final_signal = np.asarray(nk.eda_clean(epoch_data, sampling_rate=fs_data))
        final_signal = epoch_data
        # Resample data to model frequency
        if fs_data > self.fs and float.is_integer(fs_data/self.fs):
            factor = int(fs_data / self.fs)
            stages = []
            if factor == 32:
                stages = [4, 8]
            elif factor == 24:
                stages = [4, 6]
            elif factor == 16:
                stages = [4, 4]
            if len(stages) > 0:
                res_epoch = final_signal
                for q in stages:
                    res_epoch = decimate(res_epoch, q=q, ftype='iir', zero_phase=True)
                return res_epoch
            else:
                # No multiple scaling
                res_epoch = decimate(final_signal, q=int(fs_data/self.fs), ftype='iir', zero_phase=True)
                return res_epoch
        else:
            # Scaling factor is not integer
            res_epoch = resample_poly(final_signal, up=self.fs, down=fs_data)
            return res_epoch

    def preprocess_signal(self, epoch_data, method="cvxEDA"):
        """
        Computes the Skin Conductance Response (SCR) of the input GSR signal
        :param epoch_data: 1D Array of input signal
        :return: 1D Array of the resampled signal
        """
        # Apply padding to remove edge-related problems
        pad_samples = len(epoch_data)
        padded = np.pad(epoch_data, (pad_samples, pad_samples), mode='reflect')
        # Extract SCR (Skin Conductance Response)
        try:
            scr_signal = nk.eda_phasic(padded, self.fs, method=method)
            scr_signal = np.asarray(scr_signal["EDA_Phasic"])
        except IndexError:
            scr_signal = nk.eda_phasic(padded, self.fs, method="smoothmedian")
            scr_signal = np.asarray(scr_signal["EDA_Phasic"])

        center = scr_signal[pad_samples: pad_samples + len(epoch_data)]
        return center

    def entire_signal_to_scalogram_images(self, raw_signal, epoch_length=15, overlap=0.5, output_folder='Log/output_scalograms', additional_path='Dataset'):
        """
        Creates a folder of scalogram images starting from a raw signal. Used for dataset creation
        :param raw_signal: a
        :param epoch_length:
        :param overlap:
        :param num_scales:
        :param f_min:
        :param f_max:
        :param w:
        :param output_size:
        :return:
        """

        epoch_samples = int(epoch_length * self.fs)
        hop = int(epoch_samples * (1 - overlap))
        total = len(raw_signal)
        n_epochs = int(np.floor((total-epoch_samples)/hop) + 1)
        os.makedirs(output_folder, exist_ok=True)
        #os.makedirs(output_folder + "/Plots", exist_ok=True)

        final_signal = raw_signal
        img_list_path = []
        epoch_base = len(os.listdir(output_folder))
        # Process each epoch
        for idx in range(n_epochs):
            start = idx * hop
            epoch = final_signal[start:start + epoch_samples]
            epoch = self.preprocess_signal(epoch, method="sparsEDA")
            # Get scalogram image
            image = self.epoch_to_scalogram_image_pywt(epoch)
            # Save on file
            fname = output_folder + "/" + f"epoch_{idx+epoch_base}.png"
            cv2.imwrite(fname, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            fname = additional_path + fname
            img_list_path.append(fname)

        print(f"Saved {n_epochs} scalogram images to '{output_folder}'")

        return img_list_path


    def entire_signal_to_augumented_scalogram_images(self, raw_signal, epoch_length=15, overlap=0.5, output_folder='Log/output_scalograms', additional_path='Dataset', augumentation_number=2):
        """
        Creates a folder of scalogram images starting from a raw signal. Used for dataset creation
        :param raw_signal: a
        :param epoch_length:
        :param overlap:
        :param num_scales:
        :param f_min:
        :param f_max:
        :param w:
        :param output_size:
        :return:
        """

        epoch_samples = int(epoch_length * self.fs)
        hop = int(epoch_samples * (1 - overlap))
        total = len(raw_signal)
        n_epochs = int(np.floor((total-epoch_samples)/hop) + 1)
        os.makedirs(output_folder, exist_ok=True)
        #os.makedirs(output_folder + "/Plots", exist_ok=True)

        final_signal = raw_signal
        img_list_path = []
        epoch_base = len(os.listdir(output_folder))
        total = n_epochs
        # Process each epoch
        for idx in range(n_epochs):
            start = idx * hop
            epoch = final_signal[start:start + epoch_samples]
            epoch = self.preprocess_signal(epoch, method="cvxEDA")
            # Get scalogram image
            image = self.epoch_to_scalogram_image_pywt(epoch)
            # Save on file
            fname = output_folder + "/" + f"epoch_{idx+epoch_base}.png"
            cv2.imwrite(fname, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            fname = additional_path + fname
            img_list_path.append(fname)

            for a in range(augumentation_number):
                aug_epoch = augment_signal(epoch)
                epoch = self.preprocess_signal(aug_epoch, method="cvxEDA")
                # Get scalogram image
                image = self.epoch_to_scalogram_image_pywt(epoch)
                # Save on file
                fname = output_folder + "/" + f"epoch_{idx + epoch_base}_aug_{a}.png"
                cv2.imwrite(fname, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                fname = additional_path + fname
                img_list_path.append(fname)
                total += 1

        print(f"Saved {total} scalogram images to '{output_folder}'")

        return img_list_path


    def entire_signal_to_vmin_vmax(self, raw_signal, epoch_length=15, overlap=0.5, output_folder='Log/output_scalograms', additional_path='Dataset'):
        """
        Creates a folder of scalogram images starting from a raw signal. Used for dataset creation
        :param raw_signal: a
        :param epoch_length:
        :param overlap:
        :param num_scales:
        :param f_min:
        :param f_max:
        :param w:
        :param output_size:
        :return:
        """


        epoch_samples = int(epoch_length * self.fs)
        hop = int(epoch_samples * (1 - overlap))

        total = len(raw_signal)
        n_epochs = int(np.floor((total-epoch_samples)/hop) + 1)
        final_signal = raw_signal
        pmin_list = []
        pmax_list = []


        # Process each epoch
        for idx in range(n_epochs):
            start = idx * hop
            epoch = final_signal[start:start + epoch_samples]
            epoch = self.preprocess_signal(epoch, method="cvxEDA")

            coef = self.epoch_to_scalogram_coef_pywt(epoch)
            mag = np.abs(coef).ravel()
            if mag.size == 0:
                continue
            pmin_list.append(np.percentile(mag, 1.0))
            pmax_list.append(np.percentile(mag, 99.0))

        return pmin_list, pmax_list

    @staticmethod
    def plot_scalogram(coeff, freqs, time_axis):
        '''
        DEBUG ONLY; Plots a scalogram using matplotlib
        :param coeff:
        :param freqs:
        :param time_axis:
        :return:
        '''
        fig, axs = plt.subplots()
        pcm = axs.pcolormesh(time_axis, freqs, coeff, shading='auto')
        axs.set_yscale("log")
        axs.set_xlabel("Time (s)")
        axs.set_ylabel("Frequency (Hz)")
        axs.set_title("Continuous Wavelet Transform (Scaleogram)")
        fig.colorbar(pcm, ax=axs)
        plt.show()


def plot_signal_nosave(signal, title=None, xlabel='Sample', ylabel='Amplitude'):
    """
    Plots a 1D signal without saving

    :param signal: Iterable of numeric values representing the signal.
    :param title: Title of the plot.
    :param xlabel: Label for the x-axis.
    :param ylabel: Label for the y-axis.
    """
    plt.figure()
    plt.plot(signal)
    if title:
        plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.show()
    plt.close()


