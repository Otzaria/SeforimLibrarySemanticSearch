// dart:ffi binding, as a Flutter plugin (or package:seforim_search in the sibling engine) would do it.
import 'dart:convert';
import 'dart:ffi';
import 'dart:io';
import 'dart:typed_data';

typedef _OpenC = Pointer<Void> Function(Pointer<Uint8>, Size);
typedef _OpenD = Pointer<Void> Function(Pointer<Uint8>, int);
typedef _SearchC = Pointer<Uint8> Function(Pointer<Void>, Pointer<Uint8>, Size, Uint32, Pointer<Size>);
typedef _SearchD = Pointer<Uint8> Function(Pointer<Void>, Pointer<Uint8>, int, int, Pointer<Size>);
typedef _FreeC = Void Function(Pointer<Uint8>, Size);
typedef _FreeD = void Function(Pointer<Uint8>, int);

@Native<Pointer<Void> Function(IntPtr)>(symbol: 'malloc')
external Pointer<Void> _malloc(int n);
@Native<Void Function(Pointer<Void>)>(symbol: 'free')
external void _cfree(Pointer<Void> p);

Pointer<Uint8> _utf8(String s, List<int> lenOut) {
  final b = utf8.encode(s);
  final p = _malloc(b.length).cast<Uint8>();
  p.asTypedList(b.length).setAll(0, b);
  lenOut.add(b.length);
  return p;
}

void main(List<String> args) {
  final lib = DynamicLibrary.open(args[0]);
  final version = lib.lookupFunction<Uint32 Function(), int Function()>('slss_abi_version');
  final open = lib.lookupFunction<_OpenC, _OpenD>('slss_open');
  final search = lib.lookupFunction<_SearchC, _SearchD>('slss_search');
  final free = lib.lookupFunction<_FreeC, _FreeD>('slss_free');
  final close = lib.lookupFunction<Void Function(Pointer<Void>), void Function(Pointer<Void>)>('slss_close');
  print('abi=${version()}');
  final l1 = <int>[], l2 = <int>[];
  final db = _utf8(args[1], l1), q = _utf8(args[2], l2);
  final h = open(db, l1[0]);
  final outLen = _malloc(8).cast<Size>();
  final res = search(h, q, l2[0], 3, outLen);
  final n = outLen.value;
  print('dart hits ${utf8.decode(Uint8List.fromList(res.asTypedList(n)))}');
  free(res, n);
  close(h);
  for (final p in [db, q, outLen]) _cfree(p.cast());
  exit(0);
}
