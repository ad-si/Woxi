# `DirectoryName`

Returns the directory portion of a path, with a trailing slash.

```scrut
$ wo 'DirectoryName["/path/to/file.txt"]'
/path/to/
```

On Windows both `\` and `/` separate directories,
and the result is spelled with `\`.
`OperatingSystem` picks the convention explicitly:

```scrut
$ wo 'DirectoryName["C:\\Users\\me\\a.m", OperatingSystem -> "Windows"]'
C:\Users\me\
```

```scrut
$ wo 'DirectoryName["C:/Users/me/a.m", 2, OperatingSystem -> "Windows"]'
C:\Users\
```
