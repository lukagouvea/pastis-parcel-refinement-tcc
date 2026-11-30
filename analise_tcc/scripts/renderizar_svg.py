"""Conversão vetorial de SVG para PDF com librsvg/Cairo e fontes incorporadas."""
from ctypes.util import find_library
import ctypes as C
import re
import xml.etree.ElementTree as ET


def svg_to_pdf(source, target):
    """Renderiza o SVG com librsvg/Cairo, preservando texto e formas vetoriais."""
    svg = ET.parse(source).getroot()
    def points(key):
        value = svg.attrib[key]
        assert re.fullmatch(r'[0-9.]+pt', value), value
        return float(value[:-2])
    width, height = points('width'), points('height')
    for element in svg.iter():
        assert not element.tag.endswith('script')
        for attribute, value in element.attrib.items():
            if attribute.endswith('href'):
                assert value.startswith(('data:', '#')), value

    rsvg = C.CDLL(find_library('rsvg-2'))
    cairo = C.CDLL(find_library('cairo'))
    gobject = C.CDLL(find_library('gobject-2.0'))
    glib = C.CDLL(find_library('glib-2.0'))
    class Rectangle(C.Structure):
        _fields_ = [('x', C.c_double), ('y', C.c_double), ('width', C.c_double), ('height', C.c_double)]
    class GError(C.Structure):
        _fields_ = [('domain', C.c_uint), ('code', C.c_int), ('message', C.c_char_p)]
    rsvg.rsvg_handle_new_from_file.argtypes = [C.c_char_p, C.POINTER(C.POINTER(GError))]
    rsvg.rsvg_handle_new_from_file.restype = C.c_void_p
    rsvg.rsvg_handle_render_document.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(Rectangle), C.POINTER(C.POINTER(GError))]
    rsvg.rsvg_handle_render_document.restype = C.c_int
    gobject.g_object_unref.argtypes = [C.c_void_p]
    gobject.g_object_unref.restype = None
    glib.g_error_free.argtypes = [C.POINTER(GError)]
    glib.g_error_free.restype = None
    cairo.cairo_pdf_surface_create.argtypes = [C.c_char_p, C.c_double, C.c_double]
    cairo.cairo_pdf_surface_create.restype = C.c_void_p
    cairo.cairo_create.argtypes = [C.c_void_p]
    cairo.cairo_create.restype = C.c_void_p
    for name in ('cairo_destroy', 'cairo_surface_finish', 'cairo_surface_destroy'):
        function = getattr(cairo, name)
        function.argtypes = [C.c_void_p]
        function.restype = None
    cairo.cairo_surface_status.argtypes = [C.c_void_p]
    cairo.cairo_surface_status.restype = C.c_int
    error = C.POINTER(GError)()
    handle = rsvg.rsvg_handle_new_from_file(str(source).encode(), C.byref(error))
    if not handle:
        message = error.contents.message.decode() if error else 'Falha ao ler SVG'
        if error:
            glib.g_error_free(error)
        raise RuntimeError(message)
    surface = cairo.cairo_pdf_surface_create(str(target).encode(), width, height)
    context = cairo.cairo_create(surface)
    try:
        rectangle = Rectangle(0, 0, width, height)
        success = rsvg.rsvg_handle_render_document(handle, context, C.byref(rectangle), C.byref(error))
        if not success:
            raise RuntimeError(error.contents.message.decode() if error else 'Falha ao renderizar SVG')
        cairo.cairo_surface_finish(surface)
        assert cairo.cairo_surface_status(surface) == 0, target
    finally:
        cairo.cairo_destroy(context)
        cairo.cairo_surface_destroy(surface)
        gobject.g_object_unref(handle)
        if error:
            glib.g_error_free(error)
