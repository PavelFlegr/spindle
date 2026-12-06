//go:build !linux || !cgo

package gui

// RunDesktop falls back to serving on localhost when GTK/WebKitGTK is unavailable.
func (s *Server) RunDesktop() error {
	return s.ListenAndServe("127.0.0.1:8420")
}
