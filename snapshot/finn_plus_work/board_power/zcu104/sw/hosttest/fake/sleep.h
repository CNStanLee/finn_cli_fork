#ifndef FAKE_SLEEP_H
#define FAKE_SLEEP_H
int model_usleep(unsigned long us);
#define usleep(us) model_usleep(us)
#endif
