//go:build linux && cgo

package gui

/*
#cgo pkg-config: gtk+-3.0 webkit2gtk-4.1
#include <gtk/gtk.h>
#include <webkit2/webkit2.h>
#include <stdlib.h>

static void on_destroy(GtkWidget *widget, gpointer data) {
	(void)widget;
	(void)data;
	gtk_main_quit();
}

static int run_spindle_window(const char *url, const char *title, int width, int height, int devtools) {
	// Avoid NVIDIA/Wayland EGL/DMABUF black screens in WebKitGTK and keep
	// JavaScriptCore's GC signal from colliding with Go's SIGUSR1 preemption.
	setenv("WEBKIT_DISABLE_DMABUF_RENDERER", "1", 0);
	setenv("WEBKIT_DISABLE_COMPOSITING_MODE", "1", 0);

	int argc = 0;
	char **argv = NULL;
	if (!gtk_init_check(&argc, &argv)) {
		return 1;
	}

	// Prefer dark GTK chrome so window decorations match Spindle's dark UI.
	GtkSettings *gtk_settings = gtk_settings_get_default();
	if (gtk_settings != NULL) {
		g_object_set(gtk_settings, "gtk-application-prefer-dark-theme", TRUE, NULL);
	}

	g_set_prgname("spindle");
	GtkWidget *window = gtk_window_new(GTK_WINDOW_TOPLEVEL);
	gtk_window_set_title(GTK_WINDOW(window), title);
	gtk_window_set_default_size(GTK_WINDOW(window), width, height);
	gtk_window_set_icon_name(GTK_WINDOW(window), "spindle");
	g_signal_connect(window, "destroy", G_CALLBACK(on_destroy), NULL);

	WebKitWebView *webview = WEBKIT_WEB_VIEW(webkit_web_view_new());
	WebKitSettings *settings = webkit_web_view_get_settings(webview);
	webkit_settings_set_enable_javascript(settings, TRUE);
	webkit_settings_set_hardware_acceleration_policy(settings, WEBKIT_HARDWARE_ACCELERATION_POLICY_NEVER);
	webkit_settings_set_enable_developer_extras(settings, devtools ? TRUE : FALSE);

	GdkRGBA bg = { 0.067, 0.071, 0.082, 1.0 }; // #111215
	webkit_web_view_set_background_color(webview, &bg);

	gtk_container_add(GTK_CONTAINER(window), GTK_WIDGET(webview));
	webkit_web_view_load_uri(webview, url);

	gtk_widget_show_all(window);
	gtk_main();
	return 0;
}
*/
import "C"

import (
	"context"
	"fmt"
	"net"
	"net/http"
	"os"
	"runtime"
	"time"
	"unsafe"
)

// RunDesktop starts the embedded HTTP/SSE server on an ephemeral loopback port
// and opens a native GTK3 + WebKitGTK desktop window.
func (s *Server) RunDesktop() error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return fmt.Errorf("listen loopback: %w", err)
	}
	httpSrv := &http.Server{Handler: s.Handler()}
	go func() {
		_ = httpSrv.Serve(ln)
	}()
	defer func() {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		_ = httpSrv.Shutdown(ctx)
		s.agent.Close()
	}()

	url := "http://" + ln.Addr().String()
	cURL := C.CString(url)
	cTitle := C.CString("Spindle")
	defer C.free(unsafe.Pointer(cURL))
	defer C.free(unsafe.Pointer(cTitle))

	devtools := C.int(0)
	if os.Getenv("SPINDLE_DEVTOOLS") != "" {
		devtools = 1
	}

	if rc := C.run_spindle_window(cURL, cTitle, 1200, 820, devtools); rc != 0 {
		return fmt.Errorf("failed to initialize GTK display (is DISPLAY/WAYLAND_DISPLAY set?)")
	}
	return nil
}
