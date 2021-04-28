import platform
import win32com.client as com
import os
import time


Visum = com.Dispatch("Visum.Visum.210")
C = com.constants

init_time = time.time()

error_messages = ""

for i in range(100):
    try:
        Visum.ExecuteScriptFile("D:\\Dropbox\\Dropbox\\Documents\\Transportation Systems Engineering\\Thesis\\repo\\4_step_model_surrogate\\data_generation\\synthetic\\auto-network-builder-advanced.py")
    except Exception as e:
        error_messages += str(e)



del Visum

total_time = time.time() - init_time

raise Exception("Total time needed: " + str(total_time) + " Errors: " + str(error_messages))

