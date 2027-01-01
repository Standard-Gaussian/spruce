# Build libsg_metal.dylib (Bare-Metal Objective-C++ / Metal 4 core for Apple M5 Pro)
CXX      := clang++
CXXFLAGS := -O3 -std=c++17 -fobjc-arc -fPIC -Wall -Wextra -Wno-unused-parameter
LDFLAGS  := -dynamiclib -framework Metal -framework Foundation -install_name @rpath/libsg_metal.dylib

TARGET   := libsg_metal.dylib
SRCS     := sg_metal.mm
HDRS     := sg_metal.h

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRCS) $(HDRS)
	$(CXX) $(CXXFLAGS) $(SRCS) $(LDFLAGS) -o $@.tmp && mv -f $@.tmp $@

clean:
	rm -f $(TARGET) $(TARGET).tmp
