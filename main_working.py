from flask import Flask, request, render_template, redirect, url_for, session,render_template_string
from flask_wtf import FlaskForm
from wtforms import FileField, SubmitField
from werkzeug.utils import secure_filename
import os
from wtforms.validators import InputRequired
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

'''
In web development, choosing between GET and POST depends on the action being performed: 
use GET when you're requesting data and POST when you're submitting data to be processed.
'''
app = Flask(__name__)
app.config['SECRET_KEY'] = 'supersecretkey'
app.config['UPLOAD_FILES_FOLDER'] = 'static/files'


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
    
    return time,inputsignal,outputsignal

def check_all_without_arrival(time,outputsignal,gap=0.3,flip = False,location = 'bottom',test = 'geosynthetics',date = 'today'):
    
    # Normalize the output signal
    output_norm = np.zeros((outputsignal.shape))

    for n in range(output_norm.shape[0]):
        sigmax = np.nanmax(outputsignal[n])
        sigmin = np.nanmin(outputsignal[n])
        maxamp = sigmax - sigmin
        output_norm[n] = (outputsignal[n]-sigmin)/maxamp
        
    
    # Visualization
    fig5, ax5 = plt.subplots(figsize=(5,7))

    ax5.set_xlabel('time (ms)')
    ax5.set_ylabel('input(volts)', color='tab:gray')
    # ax5.set_xlim([0, 0.0015])
    flip_sign = 1
    if flip == True:
        flip_sign = -1
        
    for n in range(output_norm.shape[0]):
        ax5.plot(time[n]*1000, flip_sign * output_norm[n]-gap*n)
        ax5.set_xticks([0,0.5,1.0,1.5,2.0])
        ax5.set_ylabel('')
        ax5.set_yticklabels('')
    
    ax5.set_title("{} Location, {}".format(location,test))
    ax5.set_xlim(0,2)
    text_box = AnchoredText(date, frameon=True, loc=4, pad=0.5)
    plt.setp(text_box.patch, facecolor='white', alpha=0.5)
    plt.gca().add_artist(text_box)
    plt.grid(which='major')
    
    buf = BytesIO()
    plt.savefig(buf,format = 'png')
    plt.close()
    buf.seek(0)
    image_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    buf.close()
    return image_base64

@app.route('/', methods=['GET',"POST"])

@app.route('/upload_and_display', methods=['GET',"POST"])
def upload_and_display():
    image_base64 = None

    if request.method == 'POST':
        uploaded_files = request.files.getlist('files[]')
        for file in uploaded_files:
            if file:
                filename = secure_filename(file.filename)
                file_path = os.path.join(app.config['UPLOAD_FILES_FOLDER'] ,filename)
                file.save(file_path)

            
        time,inputsignal,outputsignal = get_files(app.config['UPLOAD_FILES_FOLDER'])

        # location = session.get('location')
        # test = session.get('test')
        # date = session.get('date')
        # print(test,date)
        # return "Data processed. Check server logs for output."
        image_base64 = check_all_without_arrival(time,outputsignal)
    # test = session.get('test', 'Unknown')
    # date = session.get('date', 'Unknown')
    # return render_template_string('''
    #     Name from previous submission: {{ test }}<br>
    #     Email from previous submission: {{ date }}<br>
    #     <form method="post">
    #         Additional Info: <input type="text" name="additional_info"><br>
    #         <input type="submit" value="Submit Additional Info">
    #     </form>
    # ''', test=test, date=date)
    return render_template('index.html', image_base64 = image_base64)


if __name__ == '__main__':
    # Create a process for the plotting function
    app.run(debug=True)