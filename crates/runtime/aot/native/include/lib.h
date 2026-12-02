# ifndef _LIB_H_
# define _LIB_H_

# include <fmt/core.h>
# include <fmt/compile.h>

# define CONCATENATE(a, b) a##b
# define CONCAT(a, b) CONCATENATE(a, b)

# define STRINGIFY(s) #s
# define TOSTRING(s) STRINGIFY(s)

# define ERROR_LOG_LEVEL 0
# define WARNING_LOG_LEVEL 1
# define INFO_LOG_LEVEL 2

# ifndef LOG_LEVEL
# define LOG_LEVEL 2
# endif

# define log_error(s, ...) \
	do { \
		if (ERROR_LOG_LEVEL <= LOG_LEVEL) { \
			fflush(stdout); \
			fmt::print(stderr, FMT_COMPILE("\033[31m[ ERROR ]   " s " @ " __FILE__ ":" TOSTRING(__LINE__) "\033[0m\n"), ##__VA_ARGS__); \
		} \
	} while (0)

# define log_warning(s, ...) \
	do { \
		if (WARNING_LOG_LEVEL <= LOG_LEVEL) { \
			fmt::print(FMT_COMPILE("\033[33m[ WARNING ] " s " @ " __FILE__ ":" TOSTRING(__LINE__) "\033[0m\n"), ##__VA_ARGS__); \
		} \
	} while (0)

# define log_info(s, ...) \
	do { \
		if (INFO_LOG_LEVEL <= LOG_LEVEL) { \
			fmt::print(FMT_COMPILE("\033[32m[ INFO ]    " s " @ " __FILE__ ":" TOSTRING(__LINE__) "\033[0m\n"), ##__VA_ARGS__); \
		} \
	} while (0)

# define panic() exit(1)

# endif // _LIB_H_
