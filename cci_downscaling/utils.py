import time


def get_time():
    return time.time()


def print_time(start_time, desc, outpath):
    output = f'Runtime {desc}: ' + time.strftime('%H:%M:%S', time.gmtime(time.time() - start_time))
    print(output)
    with open(f'{outpath}/runtime.txt', 'a') as f:
        f.write(output + '\n')


def log_ancillary_data(dataset, outpath):
    with open(f'{outpath}/ancillary_data.txt', 'a') as f:
        f.write(dataset + '\n')
