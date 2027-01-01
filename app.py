from flask import Flask, request, render_template, redirect, url_for, session,Response
from werkzeug.utils import secure_filename
import os
import pandas as pd
import numpy as np
from multiprocessing import Process
import base64
from io import BytesIO
import matplotlib
matplotlib.use('Agg')  # Use Agg backend for non-interactive plot generation
import matplotlib.pyplot as plt
import glob 
from matplotlib.offsetbox import AnchoredText
from scipy.signal import butter, lfilter
import pickle
import csv
import io

'''
In web development, choosing between GET and POST depends on the action being performed: 
use GET when you're requesting data and POST when you're submitting data to be processed.
'''
app = Flask(__name__)
app.config['SECRET_KEY'] = 'supersecretkey'
app.config['UPLOAD_FILES_FOLDER'] = 'static/files'
os.makedirs(app.config['UPLOAD_FILES_FOLDER'], exist_ok=True)
app.config['ORIGINAL_IMAGES'] = 'static/original_images'
app.config['SINGLE_SIGNAL_IMAGES'] = 'static/single_signal_images'

# Define the feature order
TEST_INFO = ["test", "date", "density", "distance", "poissons_ratio"]

def clear_static_folder(folder):
    for filename in os.listdir(folder):
        file_path = os.path.join(folder, filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)
            elif os.path.isdir(file_path):
                # If you also want to remove directories, uncomment the next line
                # shutil.rmtree(file_path)
                pass
        except Exception as e:
            print(f'Failed to delete {file_path}. Reason: {e}')

def get_files(path):
    time_list = []
    inputvoltage_list = []
    outputvoltage_list = []

    csv_files = glob.glob(os.path.join(path,"*.csv"))

    #Sort the file by the stage sequence
    csv_files.sort(key = lambda x:[len(x), x])

    for f in csv_files:
      
        # read the csv file
        data = pd.read_csv(f)
    
        # print the location and filename
        # print('Location:', f)
        # print('File Name:', f.split("\\")[-1])
 
        time_list.append(data.values[3:,0])
        inputvoltage_list.append(data.values[3:,1])
        outputvoltage_list.append(data.values[3:,2])
        
    time = np.array(time_list,dtype = "float")
    inputsignal = np.array(inputvoltage_list,dtype = "float")
    outputsignal = np.array(outputvoltage_list,dtype = "float")

    # Convert NaN to Zero
    time = np.nan_to_num(time)
    inputsignal = np.nan_to_num(inputsignal)
    outputsignal = np.nan_to_num(outputsignal)
    
    return time,inputsignal,outputsignal,csv_files

def read_single_file(data):
    time_list,inputvoltage_list,outputvoltage_list = [],[],[]

    time_list = data.values[3:,0]
    inputvoltage_list = data.values[3:,1]
    outputvoltage_list = data.values[3:,2]
        
    time = np.array(time_list,dtype = "float")
    inputsignal = np.array(inputvoltage_list,dtype = "float")
    outputsignal = np.array(outputvoltage_list,dtype = "float")

    # Convert NaN to Zero
    time = np.nan_to_num(time)
    inputsignal = np.nan_to_num(inputsignal)
    outputsignal = np.nan_to_num(outputsignal)

    return time,inputsignal,outputsignal

def check_all(time,outputsignal,FA = None,gap=0.3,flip = False,date = 'today',download = False):
    
    # Normalize the output signal
    output_norm = np.zeros((outputsignal.shape))

    for n in range(output_norm.shape[0]):
        sigmax = np.nanmax(outputsignal[n])
        sigmin = np.nanmin(outputsignal[n])
        maxamp = sigmax - sigmin
        output_norm[n] = (outputsignal[n]-sigmin)/maxamp
        
    
    # Visualization
    fig5, ax5 = plt.subplots(figsize=(3,4))
    fig5.patch.set_alpha(0.0)
    ax5.patch.set_alpha(1.0)
    if download == True:
        ax5.set_xlabel('time (ms)',color = 'black')
        ax5.tick_params(axis='x', colors='black')  # Setting the x-tick labels to white
    else:
        ax5.set_xlabel('time (ms)',color = 'white')
        ax5.tick_params(axis='x', colors='white')  # Setting the x-tick labels to white
        
    
    ax5.set_xticks([0,0.5,1.0,1.5,2.0])
    ax5.set_ylabel('')
    ax5.set_yticklabels('')
    # ax5.set_ylabel('input(volts)', color='tab:gray')
    # ax5.set_xlim([0, 0.0015])
    flip_sign = 1
    if flip == True:
        flip_sign = -1
        
    for n in range(output_norm.shape[0]):
        ax5.plot(time[n]*1000, flip_sign * output_norm[n]-gap*n)

        if FA != None:
            ax5.plot(time[n][FA[n]]*1000, \
                     flip_sign * output_norm[n][FA[n]]-gap*n,'o',\
                        markersize=5,color = "black" )
    
    # ax5.set_title("{}".format(test),color = 'white')
    ax5.set_xlim(0,2)
    text_box = AnchoredText(date, frameon=True, loc=4, pad=0.5)
    plt.setp(text_box.patch, facecolor='white', alpha=0.5)
    plt.gca().add_artist(text_box)
    plt.grid(which='major')
    fig5.tight_layout()  # otherwise the right y-label is slightly clipped
    
    buf = BytesIO()
    fig5.savefig(buf,format = 'png')
    
    plt.close()
    buf.seek(0)
    original_image_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    buf.close()
    return original_image_base64

def check_single(time,inputsignal,outputsignal,distance,\
                 highpasson = False, lowpasson = False, highpass = None,lowpass = None,first_arrival = 500, display = True):

    # sample_rate = len(curr_time) / (curr_time[-1] - curr_time[0])
    sample_rate = len(time) / (time[-1] - time[0])

    time = time*1000000 #Unit:us 
    '''Part 1 - Frequency domain of original output signal'''
    output_fft_array = np.empty(np.shape(outputsignal), dtype= float)
    freq_fft_array = np.empty(np.shape(outputsignal), dtype= float)
    output_fft_array = np.abs(np.fft.fft(outputsignal))
    freq_fft_array = np.fft.fftfreq(len(output_fft_array), 1/sample_rate)

    '''Part 2 - Filter the output signal'''
    # Create empty array for filtered signal
    output_post_array = np.empty(np.shape(outputsignal), dtype= float)

    # Both high and low pass filters are applied
    if highpasson == True and lowpasson == True:
        highpass = highpass
        lowpass = lowpass
        ## Butterworth filter design
        b_high_pass, a_high_pass = butter(N=5, Wn=highpass / (0.5 * sample_rate), btype='highpass')
        b_low_pass, a_low_pass = butter(N=5, Wn=lowpass / (0.5 * sample_rate), btype='lowpass')

        ## Apply the filter
        output_post_array = lfilter(b_high_pass, a_high_pass, outputsignal)
        output_post_array = lfilter(b_low_pass, a_low_pass, output_post_array)
    
    # Only low pass filter
    elif highpasson == False and lowpasson == True:
        lowpass = lowpass
        b_low_pass, a_low_pass = butter(N=5, Wn=lowpass / (0.5 * sample_rate), btype='lowpass')
        output_post_array = lfilter(b_low_pass, a_low_pass, outputsignal)

    # Only high pass filter
    elif highpasson == True and lowpasson == False:
        highpass = highpass
        b_high_pass, a_high_pass = butter(N=5, Wn=highpass / (0.5 * sample_rate), btype='highpass')
        output_post_array = lfilter(b_high_pass, a_high_pass, outputsignal)
    else:
        output_post_array = outputsignal

    '''Part 3 - Frequency domain of filtered output signal'''
    output_post_fft_array = np.empty(np.shape(outputsignal), dtype= float)
    output_post_fft_array = np.abs(np.fft.fft(output_post_array))

    freq_post_fft_array = np.empty(np.shape(outputsignal), dtype= float)
    freq_post_fft_array = np.fft.fftfreq(len(output_post_fft_array), 1/sample_rate)

    if display:
        '''Visualization'''
        fig, ((ax1, ax3), (ax4,ax5)) = plt.subplots(2, 2,figsize=(10,5))
        fig.patch.set_alpha(0.0)
        ax1.patch.set_alpha(1.0)
        ax3.patch.set_alpha(1.0)
        ax4.patch.set_alpha(1.0)
        ax5.patch.set_alpha(1.0)

        '''Top Left figure: Time domain of original input and output signal'''
        ax1.set_xlabel('time (us)',color = 'white')
        # ax1.set_ylabel('Magnitude', color='tab:gray')
        ax1.plot(time, inputsignal,label = 'Input Signal',color = '#13294B')
        # ax1.tick_params(axis='y', labelcolor='tab:gray')
        ax1.tick_params(axis='x', colors='white')  # Setting the x-tick labels to white
        ax1.set_xlim([0, 2000])
        ax1.set_ylabel('')
        ax1.set_yticklabels('')

        ax2 = ax1.twinx()  # instantiate a second axes that shares the same x-axis

        ax2.plot(time,outputsignal,label = 'Original Signal',color = '#FF5F05')
        helper = np.ones(len(outputsignal))
        helper = helper*np.average(outputsignal[0:250])
        ax2.plot(time, helper,'--',color = 'black')

        ax2.plot(time[first_arrival], outputsignal[first_arrival], 'o',markersize=7 ,color = '#13294B')
        curr_velocity = np.round(distance/time[first_arrival]*1000000,2) # in m/s
        ax2.text(time[first_arrival], outputsignal[first_arrival],'{} m/s'.format(curr_velocity),fontsize=13)
        ax2.set_ylabel('')
        ax2.set_yticklabels('')
        ax1.legend(loc = 'best')
        ax2.legend(loc = 'best')

        '''Top Right Figure: Frequency domain of original signal'''
        pos_freqs = freq_fft_array[:] > 0

        stemlines = ax3.stem(freq_fft_array[pos_freqs]/1000, output_fft_array[pos_freqs])
        stemlines[0].set_color('#13294B')  # Stems
        stemlines[2].set_color('#13294B') # Baseline
        stemlines[1].set_color('#13294B')   # Markers

        ax3.set_xlabel('Frequency (kHz)',color = 'white')
        ax3.tick_params(axis='x', colors='white')  # Setting the x-tick labels to white
        ax3.tick_params(axis='y', colors='white')  # Setting the x-tick labels to white
        ax3.set_xlim(0, 20)
        ax3.set_ylabel('Magnitude',color = 'white')

        if highpasson == True and lowpasson == True: 
            ax3.plot([highpass/1000, highpass/1000], [0, np.nanmax(output_fft_array[:])], 'k--', linewidth=1.5,color = '#FF5F05')
            ax3.plot([lowpass/1000, lowpass/1000], [0, np.nanmax(output_fft_array[:])], 'k--', linewidth=1.5,color = '#FF5F05')
        
        elif highpasson == False and lowpasson == True:
            ax3.plot([lowpass/1000, lowpass/1000], [0, np.nanmax(output_fft_array[:])], 'k--', linewidth=1.5,color = '#FF5F05')
        
        elif highpasson == True and lowpasson == False:
            ax3.plot([highpass/1000, highpass/1000], [0, np.nanmax(output_fft_array[:])], 'k--', linewidth=1.5,color = '#FF5F05')

        '''Bottom Left Figure: Time domain of filtered output signal'''
        ax4.set_xlabel('time (us)',color = 'white')
        # ax4.set_ylabel('Magnitude', color='tab:gray')
        ax4.plot(time, inputsignal,color = '#13294B',label = 'Input Signal',)
        # ax4.tick_params(axis='y', labelcolor='tab:gray')
        ax4.set_xlim([0, 2000])
        ax4.tick_params(axis='x', colors='white')  # Setting the x-tick labels to white
        ax4.set_yticklabels('')

        ax6 = ax4.twinx()  # instantiate a second axes that shares the same x-axis
        ax6.plot(time, output_post_array, label = 'Filtered Signal',color = '#FF5F05')
        helper = np.ones(len(output_post_array))
        helper = helper*np.average(output_post_array[0:250])
        ax6.plot(time, helper,'--',color = 'black')
        ax6.set_yticklabels('')

        ax6.plot(time[first_arrival], output_post_array[first_arrival], 'o',markersize=7 ,color = '#13294B' )
        curr_velocity = np.round(distance/time[first_arrival]*1000000,2) # in m/s
        ax6.text(time[first_arrival], output_post_array[first_arrival],'{} m/s'.format(curr_velocity),fontsize=15)
        ax4.legend(loc = 'best')
        ax6.legend(loc = 'best')

        '''Bottom Right figure: Frequency domain (Filtered Signal)'''
        # Select only the positive frequencies for plotting
        pos_freqs_post = freq_post_fft_array[:] > 0

        stemlines = ax5.stem(freq_post_fft_array[pos_freqs_post]/1000, output_post_fft_array[pos_freqs_post])
        stemlines[0].set_color('#13294B')  # Stems
        stemlines[2].set_color('#13294B') # Baseline
        stemlines[1].set_color('#13294B')   # Markers

        if highpasson == True and lowpasson == True:
            ax5.plot([highpass/1000, highpass/1000], [0, np.nanmax(output_post_fft_array[:])], 'k--', linewidth=1.5,color = '#FF5F05')
            ax5.plot([lowpass/1000, lowpass/1000], [0, np.nanmax(output_post_fft_array[:])], 'k--', linewidth=1.5,color = '#FF5F05')

        elif highpasson == False and lowpasson == True:
            ax5.plot([lowpass/1000, lowpass/1000], [0, np.nanmax(output_post_fft_array[:])], 'k--', linewidth=1.5,color = '#FF5F05')
        
        elif highpasson == True and lowpasson == False:
            ax5.plot([highpass/1000, highpass/1000], [0, np.nanmax(output_post_fft_array[:])], 'k--', linewidth=1.5,color = '#FF5F05')

        ax5.set_xlabel('Frequency (kHz)',color = 'white')
        ax5.set_xlim(0, 20)
        ax5.tick_params(axis='x', colors='white')  # Setting the x-tick labels to white
        ax5.tick_params(axis='y', colors='white')  # Setting the x-tick labels to white
        ax5.set_ylabel('Magnitude',color = 'white')

        fig.tight_layout()  # otherwise the right y-label is slightly clipped

        buf = BytesIO()
        plt.savefig(buf,format = 'png')
        plt.close()
        buf.seek(0)
        single_signal_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
        buf.close()
    
    return single_signal_base64,curr_velocity,output_post_array

def save_base64_image(image_id,image):
    image_path = os.path.join(app.config['ORIGINAL_IMAGES'],image_id)
    with open(image_path,'w') as file:
        file.write(image)
    
    session[image_id] = image_id
    return

@app.route('/logout')
def logout():
    session.clear()  # This clears the session
    clear_static_folder(app.config['UPLOAD_FILES_FOLDER'])
    clear_static_folder(app.config['ORIGINAL_IMAGES'])
    clear_static_folder(app.config['SINGLE_SIGNAL_IMAGES'])
    return redirect(url_for('index'))  # Redirect the user to the index page or a login page

@app.route('/', methods=['GET',"POST"])
def index():
    # Whenever you open the browser, clear up the session
   
    original_image = None
    original_image_to_download = None

    single_signal_image = None

    updated_image = None
    updated_image_to_download = None

    options = []
    data = []

    original_image_id = session.get('original_image_id', None)
    if original_image_id != None:
    # if 'submit' in request.form:
        # Retrieve the base64 image data from server-side storage
        original_image_path = os.path.join(app.config['ORIGINAL_IMAGES'],original_image_id)
        with open(original_image_path, 'r') as file:
            original_image = file.read()

        num_of_files = session.get('num_of_files')
        options = range(1, num_of_files + 1)
        data = session.get('data')

    single_signal_image_id = session.get('single_signal_image_id',None)
    if single_signal_image_id != None:
        # Retrieve the base64 image data from server-side storage
        single_signal_image_base64_path = os.path.join(app.config['SINGLE_SIGNAL_IMAGES'],single_signal_image_id)
        with open(single_signal_image_base64_path, 'r') as file:
            single_signal_image = file.read()
    
    updated_image_id = session.get('updated_image_id',None)
    if updated_image_id != None:
        updated_image_path = os.path.join(app.config['ORIGINAL_IMAGES'],updated_image_id)
        with open(updated_image_path, 'r') as file:
            updated_image = file.read()

    # For download usage
    original_image_id_to_download = session.get('original_image_id_to_download', None)
    if original_image_id_to_download != None:
        original_image_to_download_path = os.path.join(app.config['ORIGINAL_IMAGES'],original_image_id_to_download)
        with open(original_image_to_download_path, 'r') as file:
            original_image_to_download = file.read()
    
    updated_image_id_to_download = session.get('original_image_id_to_download', None)
    if updated_image_id_to_download != None:
        updated_image_to_download_path = os.path.join(app.config['ORIGINAL_IMAGES'],updated_image_id_to_download)
        with open(updated_image_to_download_path, 'r') as file:
            updated_image_to_download = file.read()

    return render_template('index.html',original_image = original_image, \
                           options = options,single_signal_image = single_signal_image,\
                            data = data, updated_image = updated_image,\
                                original_image_to_download = original_image_to_download,\
                                    updated_image_to_download = updated_image_to_download)

@app.route('/upload_and_display', methods=['GET',"POST"])
def upload_and_display():

    # Function 1: Save all the uploaded files into static/files (folder)
    uploaded_files = request.files.getlist('files[]')
    
    num_of_files = 0
    for file in uploaded_files:
        if file:
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FILES_FOLDER'] ,filename)
            file.save(file_path)
            num_of_files += 1
    
    # Extract data from the files uploaded
    time,_,outputsignal,csv_files = get_files(app.config['UPLOAD_FILES_FOLDER'])

    # Save the outputsignal into an array so that it can be dynamically updated for the updated signal plot
    # To do this, similar to the image, we keep the id of the array instead of directly store it into session
    # Because it is too much information for the session
    time_array_path = os.path.join(app.config['ORIGINAL_IMAGES'],'time_array.pkl')
    output_array_path = os.path.join(app.config['ORIGINAL_IMAGES'],'output_array.pkl')
    #dynamic_output_path = os.path.join(app.config['ORIGINAL_IMAGES'],'dynamic_output_array.pkl')

    with open(time_array_path, 'wb') as f:
        pickle.dump(time, f)

    with open(output_array_path, 'wb') as f:
        pickle.dump(outputsignal, f)

    
    # Store the reference in the session
    session['time_array_filepath'] = time_array_path
    session['output_array_filepath'] = output_array_path

    # Function 2: Save the number of files into session[‘num_of_files’] and create options for the dropdown menu
    session['num_of_files'] = num_of_files
    options = range(1, num_of_files + 1)

    # Function 3: Save the ordered file names into session[‘csv_files’]
    session['csv_files'] = csv_files

    # Function 4: Initialize the data table into session[‘data’]
    session['data'] = []
    for option in options:
        session['data'].append([option,500,250])
    
    # Load test properties
    for info in TEST_INFO:
        session[info] = request.form[info]
    
    # Plot the image and save it to folder
    original_image_base64 = check_all(time,outputsignal,date = session.get('date'))
    original_image_base64_to_download = check_all(time,outputsignal,date = session.get('date'),download=True)
    
    save_base64_image('original_image_id',original_image_base64)
    save_base64_image('original_image_id_to_download',original_image_base64_to_download)

    FA = []
    for item in session['data']:
        FA.append(item[1])

    updated_image_base64 = check_all(time,outputsignal,FA=FA,date = session.get('date'))
    updated_image_base64_to_download = check_all(time,outputsignal,FA=FA,date = session.get('date'),download=True)
    
    save_base64_image('updated_image_id',updated_image_base64)
    save_base64_image('updated_image_id_to_download',updated_image_base64_to_download)

    return redirect(url_for('index'))

@app.route('/single_analysis',methods=['GET',"POST"])
def single_analysis():

    # Function 1: Create detailed plot for the stage you want to analyze
    selected_option = request.form.get('stages')
    csv_files = session.get('csv_files')

    curr_path = csv_files[int(selected_option)-1]
    data = pd.read_csv(curr_path)
    time,inputsignal,outputsignal = read_single_file(data)
    distance = float(session.get('distance'))

    highpasson = 'HighPassFilter' in request.form
    lowpasson = 'LowPassFilter' in request.form
    if highpasson:
        highpass = float(request.form.get('HighPassFilterValue'))
    else:
        highpass = None

    if lowpasson:
        lowpass = float(request.form.get('LowPassFilterValue'))
    else:
        lowpass = None

    first_arrival = request.form.get('FA_index')
    if len(first_arrival) == 0:
        first_arrival = 500
    else:
        first_arrival = int(first_arrival)

    single_signal_base64,velocity,output_post_array = check_single(time,inputsignal,outputsignal,distance=distance,\
                                        highpasson = highpasson,lowpasson = lowpasson,\
                                            highpass = highpass, lowpass = lowpass,\
                                                first_arrival = first_arrival)
        
    image_id = 'single_signal_image_id'
    single_signal_image_path = os.path.join(app.config['SINGLE_SIGNAL_IMAGES'],image_id)
    with open(single_signal_image_path, 'w') as file:
        file.write(single_signal_base64)
    
    session['single_signal_image_id'] = image_id

    # Function 2: Update the data with FA index and shear wave velocity
    session['data'][int(selected_option)-1][1] = first_arrival
    session['data'][int(selected_option)-1][2] = velocity
    session.modified = True

    # Function 3: Update the overall plot
    time_array_filepath = session.get('time_array_filepath') 
    if time_array_filepath and os.path.exists(time_array_filepath):
        with open(time_array_filepath, 'rb') as f:
            time_array = pickle.load(f)

    output_array_filepath = session.get('output_array_filepath') 
    if output_array_filepath and os.path.exists(output_array_filepath):
        with open(output_array_filepath, 'rb') as f:
            dynamic_output = pickle.load(f)
    
    # Now replace the corresponding outputsignal with filter ones
    # Get the FA_index for plotting

    dynamic_output[int(selected_option)-1,:] = output_post_array

    with open(output_array_filepath, 'wb') as f:
        pickle.dump(dynamic_output, f)

    FA = []
    for item in session['data']:
        FA.append(item[1])

    updated_image_base64 = check_all(time_array,dynamic_output,FA=FA,date = session.get('date'))
     # Generate a unique ID or filename for the image
    image_id = 'updated_image_id'

    # Save the base64 image data in a server-side storage
    # This could be a file system, database, or any other server-side storage solution
    updated_image_path = os.path.join(app.config['ORIGINAL_IMAGES'],image_id)
    with open(updated_image_path, 'w') as file:
        file.write(updated_image_base64)

    # Store only the image ID in the session
    session['updated_image_id'] = image_id

    return redirect(url_for('index'))

@app.route('/download-csv')
def download_csv():
    # Create an in-memory output file
    output = io.StringIO()
    writer = csv.writer(output)

    stage,FA,velocity = [],[],[]
    if len(session['data']) != 0:
        for item in session['data']:
            stage.append(item[0])
            FA.append(item[1])
            velocity.append(item[2])
    
    density = float(session.get('density'))
    poisson_ratio = float(session.get('poissons_ratio'))
    G = density* 16.02 * np.square(velocity) / 1000000 # Unit: MPa
    G2 = G/6.895 # Unit: ksi
    E = 2 * G * (1+poisson_ratio) # Unit:MPa

    final_data = [stage,velocity,G,G2,E,FA]
    final_data = zip(*final_data)
    
    # Write data to the CSV file
    writer.writerow(['stage', 'shear wave velocity (m/s)', \
                     'shear modulus (MPa)', 'shear modulus (ksi)',\
                        'Elastic Modulus (MPa)','FA Index'])
    writer.writerows(final_data)
    # writer.writerow(['Data4', 'Data5', 'Data6'])
    
    # Move the cursor to the start of the StringIO buffer
    output.seek(0)

    # Send the buffer as a response
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment;filename=shear_wave_analysis.csv"}
    )

if __name__ == '__main__':
    # Create a process for the plotting function
    app.run(debug=True)
